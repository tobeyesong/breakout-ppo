# 🎮 Breakout PPO — Self-Learning AI Agent

A reinforcement learning agent that teaches itself to play Atari Breakout from scratch — no human gameplay data, no hardcoded rules. Just raw pixels and a reward signal.

## 🎬 Watch It Play

[![Breakout PPO Demo](https://img.shields.io/badge/YouTube-Watch%20Demo-red?style=for-the-badge&logo=youtube)](https://youtube.com/watch?v=v8D32hMqH4U&feature=youtu.be)

**[▶️ Watch the trained agent in action](https://youtube.com/watch?v=v8D32hMqH4U&feature=youtu.be)**

---

## What This Is

This project implements **Proximal Policy Optimization (PPO)** — a state-of-the-art reinforcement learning algorithm — to train an agent that learns to play Breakout through trial and error.

**The agent:**
- Sees only raw pixel frames (no game state access)
- Learns entirely through exploration and reward signals
- Develops strategies like corner shots and paddle positioning
- Achieves superhuman performance after sufficient training

## Why It's Interesting

Most game-playing demos use pre-built models or imitation learning. This one trains from zero:

1. **No human demonstrations** — the agent discovers strategies on its own
2. **No game-specific rules** — just pixels in, actions out
3. **Emergent behavior** — watch it develop tactics like "corner trapping"

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Algorithm | Proximal Policy Optimization (PPO) |
| Framework | PyTorch + Stable Baselines 3 |
| Environment | Gymnasium (Atari) + ALE |
| Training | Vectorized envs, 8 parallel workers |
| Monitoring | TensorBoard |

---

## Quick Start

```bash
# Clone the repo
git clone https://github.com/tobeyesong/breakout-ppo.git
cd breakout-ppo

# Set up environment (Python 3.11+)
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install torch stable-baselines3 gymnasium[atari] ale-py numpy tqdm

# Install Atari ROMs
python -m ale_py.import_roms
```

### Train Your Own Agent

```bash
python train_breakout.py --steps 1000000 --envs 8
```

Training 10M steps takes ~4-6 hours on a modern CPU. Use `--steps 1000000` for a quick test (~30 min).

### Watch the Agent Play

```bash
python watch_breakout.py --model models/ppo_breakout_final.zip --episodes 5
```

### Evaluate Performance

```bash
python headless_evaluation.py --model models/ppo_breakout_final.zip --episodes 100 --verbose
```

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning rate | 2.5e-4 |
| Steps per update | 128 |
| Batch size | 256 |
| PPO epochs | 4 |
| Discount (γ) | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.1 |
| Entropy coef | 0.01 |

---

## Project Structure

```
breakout-ppo/
├── train_breakout.py      # Training script
├── watch_breakout.py       # Visual evaluation
├── headless_evaluation.py  # Fast benchmarking
├── models/                 # Saved model weights
└── logs/                   # TensorBoard logs
```

---

## Monitor Training

```bash
tensorboard --logdir=logs
# Open http://localhost:6006
```

---

## What I Learned

- How PPO balances exploration vs exploitation with clipped objectives
- Frame stacking and preprocessing for Atari environments
- The importance of parallel environments for sample efficiency
- Debugging RL: reward shaping, hyperparameter sensitivity, training stability

---

## Resources

- [Stable Baselines 3 Documentation](https://stable-baselines3.readthedocs.io/)
- [PPO Paper (Schulman et al.)](https://arxiv.org/abs/1707.06347)
- [Gymnasium Atari Environments](https://gymnasium.farama.org/environments/atari/)

---

## License

MIT
