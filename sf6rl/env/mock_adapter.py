from __future__ import annotations

from typing import Any

import numpy as np

from sf6rl.env.actions import ATTACK_TABLE, DRIVE_COST, SUPER_COST, Action
from sf6rl.env.adapter import BaseSF6Adapter, GameState, MAX_DRIVE, MAX_HP, MAX_ROUND_TIME, MAX_SUPER


class MockSF6Adapter(BaseSF6Adapter):
    def __init__(self, round_time: float = 99.0, frame_skip: int = 4, seed: int = 42) -> None:
        self.round_time = float(round_time)
        self.frame_skip = int(frame_skip)
        self.rng = np.random.default_rng(seed)
        self.state = self._new_state()

    def _new_state(self) -> GameState:
        return GameState(
            hp_p1=MAX_HP,
            hp_p2=MAX_HP,
            drive_p1=MAX_DRIVE,
            drive_p2=MAX_DRIVE,
            super_p1=0.0,
            super_p2=0.0,
            distance=float(self.rng.uniform(0.35, 0.65)),
            timer=self.round_time,
        )

    def reset(self, seed: int | None = None) -> GameState:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self._new_state()
        return self.state

    def step(self, action_p1: Action, action_p2: Action) -> tuple[GameState, bool, dict[str, Any]]:
        s = self.state
        a1 = self._sanitize_action(action_p1, s.drive_p1, s.super_p1)
        a2 = self._sanitize_action(action_p2, s.drive_p2, s.super_p2)
        p1_parry_active = a1 == Action.DRIVE_PARRY and s.drive_p1 >= DRIVE_COST[Action.DRIVE_PARRY]
        p2_parry_active = a2 == Action.DRIVE_PARRY and s.drive_p2 >= DRIVE_COST[Action.DRIVE_PARRY]

        next_distance = self._update_distance(s.distance, a1, a2)
        next_timer = max(0.0, s.timer - self.frame_skip / 60.0)

        drive_p1 = s.drive_p1 - DRIVE_COST.get(a1, 0.0)
        drive_p2 = s.drive_p2 - DRIVE_COST.get(a2, 0.0)
        super_p1 = s.super_p1 - SUPER_COST.get(a1, 0.0)
        super_p2 = s.super_p2 - SUPER_COST.get(a2, 0.0)

        dmg_to_p2, drive_dmg_to_p2, super_gain_p1 = self._resolve_attack(
            actor_action=a1,
            defender_parry_active=p2_parry_active,
            distance=next_distance,
            defender_jumping=(a2 == Action.JUMP),
        )
        dmg_to_p1, drive_dmg_to_p1, super_gain_p2 = self._resolve_attack(
            actor_action=a2,
            defender_parry_active=p1_parry_active,
            distance=next_distance,
            defender_jumping=(a1 == Action.JUMP),
        )

        if p2_parry_active and dmg_to_p2 > 0.0:
            dmg_to_p2 *= 0.35
            drive_dmg_to_p2 *= 0.5
        if p1_parry_active and dmg_to_p1 > 0.0:
            dmg_to_p1 *= 0.35
            drive_dmg_to_p1 *= 0.5

        hp_p1 = np.clip(s.hp_p1 - dmg_to_p1, 0.0, MAX_HP)
        hp_p2 = np.clip(s.hp_p2 - dmg_to_p2, 0.0, MAX_HP)

        drive_p1 = np.clip(drive_p1 - drive_dmg_to_p1 + self._on_hit_drive_gain(a1, dmg_to_p2), 0.0, MAX_DRIVE)
        drive_p2 = np.clip(drive_p2 - drive_dmg_to_p2 + self._on_hit_drive_gain(a2, dmg_to_p1), 0.0, MAX_DRIVE)
        super_p1 = np.clip(super_p1 + super_gain_p1, 0.0, MAX_SUPER)
        super_p2 = np.clip(super_p2 + super_gain_p2, 0.0, MAX_SUPER)

        next_state = GameState(
            hp_p1=float(hp_p1),
            hp_p2=float(hp_p2),
            drive_p1=float(drive_p1),
            drive_p2=float(drive_p2),
            super_p1=float(super_p1),
            super_p2=float(super_p2),
            distance=float(next_distance),
            timer=float(next_timer),
            p1_crouching=1.0 if a1 == Action.CROUCH else 0.0,
            p2_crouching=1.0 if a2 == Action.CROUCH else 0.0,
            p1_jumping=1.0 if a1 == Action.JUMP else 0.0,
            p2_jumping=1.0 if a2 == Action.JUMP else 0.0,
            p1_hitstun=1.0 if dmg_to_p1 > 0.0 else 0.0,
            p2_hitstun=1.0 if dmg_to_p2 > 0.0 else 0.0,
        )

        terminated, winner = self._is_terminal(next_state)
        info = {
            "winner": winner,
            "damage_to_p1": float(dmg_to_p1),
            "damage_to_p2": float(dmg_to_p2),
        }
        self.state = next_state
        return next_state, terminated, info

    def _sanitize_action(self, action: Action, drive: float, super_meter: float) -> Action:
        drive_cost = DRIVE_COST.get(action, 0.0)
        super_cost = SUPER_COST.get(action, 0.0)
        if drive < drive_cost or super_meter < super_cost:
            return Action.IDLE
        return action

    def _update_distance(self, distance: float, action_p1: Action, action_p2: Action) -> float:
        delta = 0.0
        if action_p1 == Action.WALK_FORWARD:
            delta -= 0.05
        if action_p2 == Action.WALK_FORWARD:
            delta -= 0.05
        if action_p1 == Action.WALK_BACK:
            delta += 0.04
        if action_p2 == Action.WALK_BACK:
            delta += 0.04
        if action_p1 == Action.JUMP:
            delta -= 0.02
        if action_p2 == Action.JUMP:
            delta -= 0.02
        return float(np.clip(distance + delta, 0.05, 1.0))

    def _resolve_attack(
        self,
        actor_action: Action,
        defender_parry_active: bool,
        distance: float,
        defender_jumping: bool,
    ) -> tuple[float, float, float]:
        profile = ATTACK_TABLE.get(actor_action)
        if profile is None:
            return 0.0, 0.0, 0.0
        if distance > profile["range"]:
            return 0.0, 0.0, 0.0
        if actor_action == Action.THROW and defender_jumping:
            return 0.0, 0.0, 0.0

        accuracy = profile["accuracy"]
        if defender_parry_active:
            accuracy *= 0.65

        if float(self.rng.random()) > accuracy:
            return 0.0, 0.0, 0.0

        return profile["damage"], profile["drive_damage"], profile["super_gain"]

    def _on_hit_drive_gain(self, action: Action, damage: float) -> float:
        if damage <= 0.0:
            return 0.0
        if action in (Action.LIGHT, Action.MEDIUM, Action.HEAVY):
            return 0.10
        if action in (Action.SPECIAL, Action.OD_SPECIAL, Action.DRIVE_IMPACT):
            return 0.15
        return 0.05

    def _is_terminal(self, state: GameState) -> tuple[bool, str]:
        if state.hp_p1 <= 0.0 and state.hp_p2 <= 0.0:
            return True, "draw"
        if state.hp_p1 <= 0.0:
            return True, "p2"
        if state.hp_p2 <= 0.0:
            return True, "p1"
        if state.timer <= 0.0:
            if state.hp_p1 > state.hp_p2:
                return True, "p1"
            if state.hp_p2 > state.hp_p1:
                return True, "p2"
            return True, "draw"
        return False, "none"
