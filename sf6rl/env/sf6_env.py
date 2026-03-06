from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sf6rl.env.actions import ACTION_DIM, Action
from sf6rl.env.adapter import BaseSF6Adapter, GameState
from sf6rl.selfplay.opponents import OpponentPolicy


OBS_DIM = 16


class SF6Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, adapter: BaseSF6Adapter, reward_fn: Any, opponent: OpponentPolicy) -> None:
        self.adapter = adapter
        self.reward_fn = reward_fn
        self.opponent = opponent
        self.state: GameState | None = None

        self.action_space = spaces.Discrete(ACTION_DIM)
        low = np.array([0, 0, 0, 0, -1, 0] + [0] * 10, dtype=np.float32)
        high = np.array([1, 1, 1, 1, 1, 1] + [1] * 10, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def set_opponent(self, opponent: OpponentPolicy) -> None:
        self.opponent = opponent
        self.opponent.reset()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.state = self.adapter.reset(seed=seed)
        self.opponent.reset()
        return self.state.to_observation("p1"), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.state is None:
            raise RuntimeError("Environment must be reset before step().")

        opp_obs = self.state.to_observation("p2")
        opp_action = int(self.opponent.act(opp_obs))
        next_state, terminated, info = self.adapter.step(Action(int(action)), Action(int(opp_action)))
        reward = float(self.reward_fn(self.state, next_state, terminated, info))

        self.state = next_state
        truncated = False
        info = dict(info)
        info["opponent_action"] = opp_action
        return next_state.to_observation("p1"), reward, terminated, truncated, info
