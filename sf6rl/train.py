from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from sf6rl.config import load_config
from sf6rl.env.frame_stack import FrameStack1D
from sf6rl.env.mock_adapter import MockSF6Adapter
from sf6rl.env.reward import RewardWeights, ShapedReward
from sf6rl.env.sf6_env import SF6Env
from sf6rl.rl.model import ActorCriticMLP
from sf6rl.rl.ppo import PPOHyperParams, train_ppo
from sf6rl.selfplay.opponents import RandomOpponent, RuleBasedOpponent
from sf6rl.selfplay.pool import OpponentPool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SF6 baseline with PPO + self-play pool.")
    parser.add_argument("--config", type=str, default="configs/baseline_ppo_selfplay.yaml")
    parser.add_argument("--output", type=str, default="runs/baseline")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    adapter = MockSF6Adapter(round_time=cfg.env.round_time, frame_skip=cfg.env.frame_skip, seed=cfg.seed)
    reward_fn = ShapedReward(
        RewardWeights(
            hp_coef=cfg.reward.hp_coef,
            drive_coef=cfg.reward.drive_coef,
            spacing_coef=cfg.reward.spacing_coef,
            win_bonus=cfg.reward.win_bonus,
            lose_penalty=cfg.reward.lose_penalty,
        )
    )
    env = SF6Env(adapter=adapter, reward_fn=reward_fn, opponent=RandomOpponent(seed=cfg.seed))
    if cfg.env.frame_stack > 1:
        env = FrameStack1D(env, num_stack=cfg.env.frame_stack)

    obs_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)
    model = ActorCriticMLP(obs_dim=obs_dim, action_dim=action_dim, hidden_sizes=cfg.model.hidden_sizes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ppo.learning_rate, eps=1e-5)

    scripted = [RandomOpponent(seed=cfg.seed), RuleBasedOpponent(seed=cfg.seed + 1)]
    opponent_pool = OpponentPool(
        scripted_policies=scripted,
        max_snapshots=cfg.selfplay.max_snapshots,
        scripted_ratio=cfg.selfplay.scripted_ratio,
        seed=cfg.seed,
    )
    opponent_pool.add_snapshot(model.state_dict())

    hparams = PPOHyperParams(
        total_timesteps=cfg.ppo.total_timesteps,
        rollout_steps=cfg.ppo.rollout_steps,
        num_minibatches=cfg.ppo.num_minibatches,
        update_epochs=cfg.ppo.update_epochs,
        learning_rate=cfg.ppo.learning_rate,
        gamma=cfg.ppo.gamma,
        gae_lambda=cfg.ppo.gae_lambda,
        clip_coef=cfg.ppo.clip_coef,
        ent_coef=cfg.ppo.ent_coef,
        vf_coef=cfg.ppo.vf_coef,
        max_grad_norm=cfg.ppo.max_grad_norm,
        target_kl=cfg.ppo.target_kl,
    )

    model_builder = lambda: ActorCriticMLP(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=cfg.model.hidden_sizes,
    )

    train_ppo(
        env=env,
        model=model,
        optimizer=optimizer,
        hparams=hparams,
        opponent_pool=opponent_pool,
        model_builder=model_builder,
        save_dir=output_dir,
        snapshot_interval_updates=cfg.selfplay.snapshot_interval_updates,
        save_interval_updates=cfg.selfplay.save_interval_updates,
        device=device,
        seed=cfg.seed,
    )
    torch.save(model.state_dict(), output_dir / "final_model.pt")
    print(f"Training finished. Final model: {output_dir / 'final_model.pt'}")


if __name__ == "__main__":
    main()
