from __future__ import annotations

import copy
from collections import deque
from typing import Callable

import numpy as np
import torch

from sf6rl.selfplay.opponents import OpponentPolicy, SnapshotOpponent


class OpponentPool:
    def __init__(
        self,
        scripted_policies: list[OpponentPolicy],
        max_snapshots: int = 20,
        scripted_ratio: float = 0.35,
        seed: int = 42,
    ) -> None:
        if not scripted_policies:
            raise ValueError("scripted_policies must not be empty.")
        self.scripted_policies = scripted_policies
        self.max_snapshots = int(max_snapshots)
        self.scripted_ratio = float(scripted_ratio)
        self.rng = np.random.default_rng(seed)
        self.snapshots: deque[dict[str, torch.Tensor]] = deque(maxlen=self.max_snapshots)

    def add_snapshot(self, state_dict: dict[str, torch.Tensor]) -> None:
        frozen = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
        self.snapshots.append(frozen)

    def sample(self, model_builder: Callable[[], torch.nn.Module]) -> OpponentPolicy:
        if not self.snapshots or float(self.rng.random()) < self.scripted_ratio:
            idx = int(self.rng.integers(0, len(self.scripted_policies)))
            return copy.deepcopy(self.scripted_policies[idx])

        idx = int(self.rng.integers(0, len(self.snapshots)))
        model = model_builder()
        model.load_state_dict(self.snapshots[idx])
        return SnapshotOpponent(model=model, name=f"snapshot_{idx}")
