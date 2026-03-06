from __future__ import annotations

import argparse

import torch

from sf6rl.config import load_config
from sf6rl.env.frame_stack import FrameStack1D
from sf6rl.env.mock_adapter import MockSF6Adapter
from sf6rl.env.reward import RewardWeights, ShapedReward
from sf6rl.env.sf6_env import SF6Env
from sf6rl.rl.model import ActorCriticMLP
from sf6rl.selfplay.opponents import OpponentPolicy, RandomOpponent, RuleBasedOpponent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained SF6 policy.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/baseline_ppo_selfplay.yaml")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--opponent", type=str, choices=["random", "rule"], default="rule")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    adapter = MockSF6Adapter(round_time=cfg.env.round_time, frame_skip=cfg.env.frame_skip, seed=cfg.seed + 999)
    reward_fn = ShapedReward(RewardWeights(**cfg.reward.__dict__))
    opponent: OpponentPolicy = RuleBasedOpponent(seed=cfg.seed + 222)
    if args.opponent == "random":
        opponent = RandomOpponent(seed=cfg.seed + 111)
    env = SF6Env(adapter=adapter, reward_fn=reward_fn, opponent=opponent)
    if cfg.env.frame_stack > 1:
        env = FrameStack1D(env, num_stack=cfg.env.frame_stack)

    obs_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)
    model = ActorCriticMLP(obs_dim=obs_dim, action_dim=action_dim, hidden_sizes=cfg.model.hidden_sizes).to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    wins = 0
    losses = 0
    draws = 0
    avg_reward = 0.0

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=cfg.seed + ep)
        done = False
        ep_reward = 0.0
        winner = "none"
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits, _ = model(obs_t)
            action = int(torch.argmax(logits, dim=-1).item())
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            done = bool(terminated or truncated)
            winner = str(info.get("winner", "none"))

        avg_reward += ep_reward
        if winner == "p1":
            wins += 1
        elif winner == "p2":
            losses += 1
        else:
            draws += 1

    avg_reward /= max(1, args.episodes)
    print(f"Episodes: {args.episodes}")
    print(f"Win/Loss/Draw: {wins}/{losses}/{draws}")
    print(f"Win Rate: {wins / max(1, args.episodes):.3f}")
    print(f"Avg Episode Reward: {avg_reward:.3f}")


if __name__ == "__main__":
    main()
