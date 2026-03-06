from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from sf6rl.env.actions import Action


MAX_HP = 10_000.0
MAX_DRIVE = 6.0
MAX_SUPER = 3.0
MAX_ROUND_TIME = 99.0


@dataclass
class GameState:
    hp_p1: float
    hp_p2: float
    drive_p1: float
    drive_p2: float
    super_p1: float
    super_p2: float
    distance: float
    timer: float
    p1_crouching: float = 0.0
    p2_crouching: float = 0.0
    p1_jumping: float = 0.0
    p2_jumping: float = 0.0
    p1_hitstun: float = 0.0
    p2_hitstun: float = 0.0

    def to_observation(self, perspective: str = "p1") -> np.ndarray:
        if perspective not in {"p1", "p2"}:
            raise ValueError(f"Invalid perspective: {perspective}")

        if perspective == "p1":
            hp_self, hp_opp = self.hp_p1 / MAX_HP, self.hp_p2 / MAX_HP
            drive_self, drive_opp = self.drive_p1 / MAX_DRIVE, self.drive_p2 / MAX_DRIVE
            super_self, super_opp = self.super_p1 / MAX_SUPER, self.super_p2 / MAX_SUPER
            crouch_self, crouch_opp = self.p1_crouching, self.p2_crouching
            jump_self, jump_opp = self.p1_jumping, self.p2_jumping
            hitstun_self, hitstun_opp = self.p1_hitstun, self.p2_hitstun
            distance = self.distance
        else:
            hp_self, hp_opp = self.hp_p2 / MAX_HP, self.hp_p1 / MAX_HP
            drive_self, drive_opp = self.drive_p2 / MAX_DRIVE, self.drive_p1 / MAX_DRIVE
            super_self, super_opp = self.super_p2 / MAX_SUPER, self.super_p1 / MAX_SUPER
            crouch_self, crouch_opp = self.p2_crouching, self.p1_crouching
            jump_self, jump_opp = self.p2_jumping, self.p1_jumping
            hitstun_self, hitstun_opp = self.p2_hitstun, self.p1_hitstun
            distance = -self.distance

        burnout_self = 1.0 if drive_self <= 0.0 else 0.0
        burnout_opp = 1.0 if drive_opp <= 0.0 else 0.0
        timer_norm = np.clip(self.timer / MAX_ROUND_TIME, 0.0, 1.0)

        return np.array(
            [
                hp_self,
                hp_opp,
                drive_self,
                drive_opp,
                np.clip(distance, -1.0, 1.0),
                timer_norm,
                crouch_self,
                crouch_opp,
                jump_self,
                jump_opp,
                hitstun_self,
                hitstun_opp,
                burnout_self,
                burnout_opp,
                super_self,
                super_opp,
            ],
            dtype=np.float32,
        )


class BaseSF6Adapter(ABC):
    @abstractmethod
    def reset(self, seed: int | None = None) -> GameState:
        raise NotImplementedError

    @abstractmethod
    def step(self, action_p1: Action, action_p2: Action) -> tuple[GameState, bool, dict[str, Any]]:
        raise NotImplementedError
