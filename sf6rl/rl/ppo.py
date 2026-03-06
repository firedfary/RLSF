from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

from sf6rl.rl.model import ActorCriticMLP
from sf6rl.selfplay.pool import OpponentPool


@dataclass
class PPOHyperParams:
    total_timesteps: int
    rollout_steps: int
    num_minibatches: int
    update_epochs: int
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_coef: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    target_kl: float


def train_ppo(
    env,
    model: ActorCriticMLP,
    optimizer: Optimizer,
    hparams: PPOHyperParams,
    opponent_pool: OpponentPool,
    model_builder,
    save_dir: Path,
    snapshot_interval_updates: int,
    save_interval_updates: int,
    device: torch.device,
    seed: int,
) -> None:
    obs_dim = int(env.observation_space.shape[0])
    rollout_steps = int(hparams.rollout_steps)

    obs_buf = torch.zeros((rollout_steps, obs_dim), dtype=torch.float32, device=device)
    actions_buf = torch.zeros(rollout_steps, dtype=torch.int64, device=device)
    logprobs_buf = torch.zeros(rollout_steps, dtype=torch.float32, device=device)
    rewards_buf = torch.zeros(rollout_steps, dtype=torch.float32, device=device)
    dones_buf = torch.zeros(rollout_steps, dtype=torch.float32, device=device)
    values_buf = torch.zeros(rollout_steps, dtype=torch.float32, device=device)

    model.train()
    global_step = 0
    num_updates = hparams.total_timesteps // rollout_steps
    minibatch_size = rollout_steps // hparams.num_minibatches
    if minibatch_size < 1:
        raise ValueError("num_minibatches is too large for rollout_steps.")

    obs, _ = env.reset(seed=seed)
    env.set_opponent(opponent_pool.sample(model_builder))
    episode_return = 0.0
    returns_window: list[float] = []

    for update in range(1, num_updates + 1):
        for step in range(rollout_steps):
            global_step += 1
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                action_t, logprob_t, _, value_t = model.get_action_and_value(obs_t)

            next_obs, reward, terminated, truncated, _ = env.step(int(action_t.item()))
            done = bool(terminated or truncated)

            obs_buf[step] = obs_t
            actions_buf[step] = action_t.squeeze(0)
            logprobs_buf[step] = logprob_t.squeeze(0)
            rewards_buf[step] = float(reward)
            dones_buf[step] = float(done)
            values_buf[step] = value_t.squeeze(0)

            obs = next_obs
            episode_return += float(reward)

            if done:
                returns_window.append(episode_return)
                episode_return = 0.0
                obs, _ = env.reset()
                env.set_opponent(opponent_pool.sample(model_builder))

        with torch.no_grad():
            next_value = model.get_value(torch.as_tensor(obs, dtype=torch.float32, device=device)).squeeze(0)

        advantages = torch.zeros_like(rewards_buf, device=device)
        last_gae_lambda = torch.tensor(0.0, dtype=torch.float32, device=device)
        for t in reversed(range(rollout_steps)):
            if t == rollout_steps - 1:
                next_non_terminal = 1.0 - dones_buf[t]
                next_values = next_value
            else:
                next_non_terminal = 1.0 - dones_buf[t]
                next_values = values_buf[t + 1]
            delta = rewards_buf[t] + hparams.gamma * next_values * next_non_terminal - values_buf[t]
            last_gae_lambda = delta + hparams.gamma * hparams.gae_lambda * next_non_terminal * last_gae_lambda
            advantages[t] = last_gae_lambda
        returns = advantages + values_buf

        b_obs = obs_buf
        b_actions = actions_buf
        b_logprobs = logprobs_buf
        b_advantages = advantages
        b_returns = returns
        b_values = values_buf

        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std(unbiased=False) + 1e-8)

        clip_fracs: list[float] = []
        for _epoch in range(hparams.update_epochs):
            idxs = torch.randperm(rollout_steps, device=device)
            for start in range(0, rollout_steps, minibatch_size):
                mb_idx = idxs[start : start + minibatch_size]
                _, new_logprob, entropy, new_value = model.get_action_and_value(b_obs[mb_idx], b_actions[mb_idx])
                log_ratio = new_logprob - b_logprobs[mb_idx]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_fracs.append(((ratio - 1.0).abs() > hparams.clip_coef).float().mean().item())

                mb_adv = b_advantages[mb_idx]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - hparams.clip_coef, 1.0 + hparams.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                value_loss_unclipped = (new_value - b_returns[mb_idx]) ** 2
                v_clipped = b_values[mb_idx] + torch.clamp(
                    new_value - b_values[mb_idx], -hparams.clip_coef, hparams.clip_coef
                )
                value_loss_clipped = (v_clipped - b_returns[mb_idx]) ** 2
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - hparams.ent_coef * entropy_loss + hparams.vf_coef * value_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), hparams.max_grad_norm)
                optimizer.step()

            if approx_kl > hparams.target_kl:
                break

        if update % snapshot_interval_updates == 0:
            opponent_pool.add_snapshot(model.state_dict())

        if update % save_interval_updates == 0:
            ckpt_path = save_dir / f"checkpoint_update_{update}.pt"
            torch.save(model.state_dict(), ckpt_path)

        mean_return = float(np.mean(returns_window[-20:])) if returns_window else 0.0
        mean_clipfrac = float(np.mean(clip_fracs)) if clip_fracs else 0.0
        print(
            f"[update {update:04d}/{num_updates}] step={global_step} "
            f"ep_ret20={mean_return:+.3f} clipfrac={mean_clipfrac:.3f}"
        )
