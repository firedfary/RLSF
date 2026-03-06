from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import numpy as np
import torch

from sf6rl.env.actions import ACTION_DIM, Action
from sf6rl.rl.model import ActorCriticMLP


class OpponentPolicy(ABC):
    name = "opponent"

    def reset(self) -> None:
        return None

    @abstractmethod
    def act(self, obs: np.ndarray) -> int:
        raise NotImplementedError


class RandomOpponent(OpponentPolicy):
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        _ = obs
        return int(self.rng.integers(0, ACTION_DIM))


class RuleBasedOpponent(OpponentPolicy):
    name = "rule_based"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        hp_self, hp_opp = obs[0], obs[1]
        drive_self = obs[2]
        distance = abs(obs[4])
        timer = obs[5]

        if distance > 0.55:
            return int(Action.WALK_FORWARD)
        if distance < 0.10:
            return int(Action.THROW if self.rng.random() < 0.6 else Action.WALK_BACK)

        if hp_self < 0.35 and drive_self >= 0.16:
            if self.rng.random() < 0.35:
                return int(Action.DRIVE_PARRY)
        if hp_opp < 0.25 and obs[14] >= (1.0 / 3.0):
            if self.rng.random() < 0.30:
                return int(Action.SUPER_ART)
        if timer < 0.20:
            return int(Action.MEDIUM)

        roll = self.rng.random()
        if drive_self >= 0.33 and roll < 0.15:
            return int(Action.DRIVE_IMPACT)
        if drive_self >= 0.33 and roll < 0.30:
            return int(Action.OD_SPECIAL)
        if roll < 0.55:
            return int(Action.MEDIUM)
        if roll < 0.80:
            return int(Action.LIGHT)
        return int(Action.SPECIAL)


class SnapshotOpponent(OpponentPolicy):
    def __init__(self, model: ActorCriticMLP, name: str = "snapshot") -> None:
        self.name = name
        self.model = copy.deepcopy(model).cpu().eval()

    def act(self, obs: np.ndarray) -> int:
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.model(obs_t)
        return int(torch.argmax(logits, dim=-1).item())
