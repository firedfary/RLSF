from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    round_time: float = 99.0
    frame_skip: int = 4
    frame_stack: int = 4


@dataclass
class RewardConfig:
    hp_coef: float = 1.0
    drive_coef: float = 0.2
    spacing_coef: float = 0.02
    win_bonus: float = 1.0
    lose_penalty: float = -1.0


@dataclass
class ModelConfig:
    hidden_sizes: tuple[int, int] = (256, 256)


@dataclass
class PPOConfig:
    total_timesteps: int = 300_000
    rollout_steps: int = 1024
    num_minibatches: int = 8
    update_epochs: int = 6
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03


@dataclass
class SelfPlayConfig:
    scripted_ratio: float = 0.35
    max_snapshots: int = 20
    snapshot_interval_updates: int = 8
    save_interval_updates: int = 10


@dataclass
class ExperimentConfig:
    seed: int = 42
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)


def _merge(defaults: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(defaults)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    user_cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    defaults = {
        "seed": 42,
        "env": EnvConfig().__dict__,
        "reward": RewardConfig().__dict__,
        "model": {"hidden_sizes": list(ModelConfig().hidden_sizes)},
        "ppo": PPOConfig().__dict__,
        "selfplay": SelfPlayConfig().__dict__,
    }
    cfg = _merge(defaults, user_cfg)

    model_hidden = tuple(cfg["model"].get("hidden_sizes", [256, 256]))
    return ExperimentConfig(
        seed=int(cfg["seed"]),
        env=EnvConfig(**cfg["env"]),
        reward=RewardConfig(**cfg["reward"]),
        model=ModelConfig(hidden_sizes=model_hidden),  # type: ignore[arg-type]
        ppo=PPOConfig(**cfg["ppo"]),
        selfplay=SelfPlayConfig(**cfg["selfplay"]),
    )
