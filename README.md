# SF6-RL Baseline Framework

This repository provides a practical baseline to train an RL agent for automating gameplay decisions in Street Fighter 6.
The current scope is a full training scaffold with a mock combat adapter, so the same trainer can later be reused with a real game adapter.

## Research-driven selection

Based on recent RL progress and fighting-game benchmarks, the baseline here uses:

- `PPO (IPPO-style single learner)`
- `Self-play with an opponent pool (PSRO-lite)`
- `Frame-stacked observations for short-term temporal context`

Why this choice:

- DreamerV3 shows strong cross-domain robustness for world-model RL, but integration cost is higher for a first implementation.
- AlphaStar demonstrates league/self-play as a core mechanism in competitive multi-agent games.
- FightLadder (ICML 2024) highlights IPPO / PSRO / FSP as key baselines in 2D fighting games.
- DIAMBRA reports PPO-friendly abstractions for fighting-game environments.
- DiscoRL (Nature 2025) indicates auto-discovered RL algorithms are an emerging frontier, but still high-overhead for a first engineering baseline.

## SF6 gameplay mapping in this baseline

The mock adapter models core gameplay signals and constraints:

- Two-player round outcome by HP and timer.
- Resource systems: Drive and Super meters.
- Modern-control-inspired discrete action set:
  `idle`, `move`, `normal`, `special`, `OD`, `drive impact`, `parry`, `throw`, `super`.

This gives a stable interface for training while real-game integration is pending.

## Project layout

```text
configs/
  baseline_ppo_selfplay.yaml
sf6rl/
  config.py
  train.py
  evaluate.py
  env/
    actions.py
    adapter.py
    mock_adapter.py
    reward.py
    sf6_env.py
    frame_stack.py
  rl/
    model.py
    ppo.py
  selfplay/
    opponents.py
    pool.py
requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
python -m sf6rl.train --config configs/baseline_ppo_selfplay.yaml --output runs/baseline
python -m sf6rl.evaluate --checkpoint runs/baseline/final_model.pt --episodes 50
```

## Swap in a real SF6 adapter

Replace `sf6rl/env/mock_adapter.py` with a real game adapter implementation:

- `reset()`: start a round and return initial state.
- `step(action_p1, action_p2)`: execute both actions and return next state and terminal flag.

No trainer rewrite is required if the same adapter interface is preserved.

## Sources

- DreamerV3: https://arxiv.org/abs/2301.04104
- AlphaStar (Nature): https://www.nature.com/articles/s41586-019-1724-z
- Never Give Up (ICLR): https://openreview.net/forum?id=Sye57xStvB
- R2D2 (ICLR): https://openreview.net/forum?id=r1lyTjAqYX
- FightLadder (ICML 2024): https://proceedings.mlr.press/v235/zhang24ab.html
- DIAMBRA Arena paper: https://arxiv.org/abs/2211.11603
- DiscoRL (Nature 2025): https://www.nature.com/articles/s41586-025-09143-8
- Capcom SF6 controls page: https://game.capcom.com/manual/SF6/locale/en/page/124
- Capcom Drive System update: https://www.capcom-games.com/en-us/2022/06/02/street-fighter-6-year-1-june-update/
