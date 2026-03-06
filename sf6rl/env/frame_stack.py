from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class FrameStack1D(gym.Wrapper):
    def __init__(self, env: gym.Env[np.ndarray, int], num_stack: int = 4) -> None:
        super().__init__(env)
        self.num_stack = int(num_stack)
        if self.num_stack < 1:
            raise ValueError("num_stack must be >= 1")

        obs_shape = env.observation_space.shape
        if obs_shape is None or len(obs_shape) != 1:
            raise ValueError("FrameStack1D expects 1D observation space.")

        self.base_dim = int(obs_shape[0])
        low = np.tile(env.observation_space.low, self.num_stack)
        high = np.tile(env.observation_space.high, self.num_stack)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self._frames: deque[np.ndarray] = deque(maxlen=self.num_stack)

    def _get_stacked(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=0).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._frames.clear()
        for _ in range(self.num_stack):
            self._frames.append(np.array(obs, dtype=np.float32))
        return self._get_stacked(), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(np.array(obs, dtype=np.float32))
        return self._get_stacked(), reward, terminated, truncated, info
