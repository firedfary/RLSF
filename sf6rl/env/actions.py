from __future__ import annotations

from enum import IntEnum


class Action(IntEnum):
    IDLE = 0
    WALK_FORWARD = 1
    WALK_BACK = 2
    CROUCH = 3
    JUMP = 4
    LIGHT = 5
    MEDIUM = 6
    HEAVY = 7
    SPECIAL = 8
    OD_SPECIAL = 9
    DRIVE_IMPACT = 10
    DRIVE_PARRY = 11
    THROW = 12
    SUPER_ART = 13


ALL_ACTIONS = [int(a) for a in Action]
ACTION_DIM = len(ALL_ACTIONS)


ATTACK_TABLE: dict[Action, dict[str, float]] = {
    Action.LIGHT: {"range": 0.20, "damage": 240.0, "accuracy": 0.90, "drive_damage": 0.12, "super_gain": 0.08},
    Action.MEDIUM: {"range": 0.28, "damage": 420.0, "accuracy": 0.85, "drive_damage": 0.18, "super_gain": 0.12},
    Action.HEAVY: {"range": 0.34, "damage": 640.0, "accuracy": 0.78, "drive_damage": 0.26, "super_gain": 0.18},
    Action.SPECIAL: {"range": 0.40, "damage": 760.0, "accuracy": 0.72, "drive_damage": 0.32, "super_gain": 0.22},
    Action.OD_SPECIAL: {"range": 0.42, "damage": 940.0, "accuracy": 0.74, "drive_damage": 0.45, "super_gain": 0.26},
    Action.DRIVE_IMPACT: {"range": 0.33, "damage": 820.0, "accuracy": 0.70, "drive_damage": 1.30, "super_gain": 0.25},
    Action.THROW: {"range": 0.12, "damage": 1000.0, "accuracy": 0.80, "drive_damage": 0.00, "super_gain": 0.10},
    Action.SUPER_ART: {"range": 0.45, "damage": 1900.0, "accuracy": 0.66, "drive_damage": 0.55, "super_gain": 0.00},
}


DRIVE_COST: dict[Action, float] = {
    Action.OD_SPECIAL: 2.0,
    Action.DRIVE_IMPACT: 1.0,
    Action.DRIVE_PARRY: 0.5,
}


SUPER_COST: dict[Action, float] = {
    Action.SUPER_ART: 1.0,
}
