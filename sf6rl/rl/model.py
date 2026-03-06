from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torch.distributions.categorical import Categorical


class ActorCriticMLP(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: Sequence[int] = (256, 256)) -> None:
        super().__init__()
        if len(hidden_sizes) < 1:
            raise ValueError("hidden_sizes must contain at least one layer size.")

        layers: list[nn.Module] = []
        last_dim = obs_dim
        for h in hidden_sizes:
            layers.extend([nn.Linear(last_dim, int(h)), nn.Tanh()])
            last_dim = int(h)
        self.backbone = nn.Sequential(*layers)
        self.actor = nn.Linear(last_dim, action_dim)
        self.critic = nn.Linear(last_dim, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        x = self.backbone(obs)
        logits = self.actor(x)
        value = self.critic(x).squeeze(-1)
        return logits, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        _, value = self.forward(obs)
        return value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value
