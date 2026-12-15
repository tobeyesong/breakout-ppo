# Breakout PPO · Training explorer

I trained a convolutional policy to play Atari Breakout from four stacked grayscale frames and a reward signal. The agent learned by trial and error across eight parallel environments.

[Watch the trained agent](https://youtu.be/v8D32hMqH4U) · [Open the research notebook](notebook/Report.ipynb) · [Get the interactive report](docs/index.html)

[![Mean training reward rising from 0 to 352.28 over ten million steps](docs/reward.svg)](docs/index.html)

## Explore the original run

Open [docs/index.html](docs/index.html) locally. On GitHub, choose **Download raw file** and open the saved HTML in a browser. No server, Python install or API key is needed.

- Inspect all **9,766** recorded reward samples using the pointer, slider or arrow keys.
- Switch between reward, episode length, entropy loss and explained variance. The selected timestep carries across metrics.
- Compare raw values with a trailing average over 25 or 100 observations. Export the selected raw series as CSV.
- Load a local evaluation report to compare checkpoints on the same episode seeds. Files stay on your machine.

The training curve reached **360.08** at step **9,379,840**, then finished at **352.28** after **10,000,384** transitions. Each PPO rollout collected 8 × 128 transitions, so the last complete rollout went slightly beyond the ten-million-step target. The included data comes from the original TensorBoard run. Only step numbers and four numeric signals are embedded, rounded to six decimal places.

The [original notebook](notebook/Report.ipynb) also records a separate 100-episode headless evaluation.

| Mean score | Median | Standard deviation | Range | Mean episode length |
| ---: | ---: | ---: | ---: | ---: |
| 341.99 | 387.00 | 100.02 | 25–437 | 2,812.71 steps |

The median exceeds the mean by 45 points. A single high-scoring recording can hide poor episodes. The checkpoint comparison therefore shows the full range, standard deviation and how often a candidate beats the baseline on a paired seed. The original evaluation has only summary statistics in this repo. Its per-episode results have not been reconstructed.

## Reproduce the workflow

The project uses Python 3.11+, Stable Baselines3, PyTorch, Gymnasium and ALE. The original checkpoint used Stable Baselines3 2.6.0. No model weights are distributed here. Only load checkpoint files you trust.

```sh
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell uses .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Train and preserve intermediate policies

```sh
python train_breakout.py --steps 1000000 --envs 8 --seed 42 --checkpoint-every 250000
```

The interval counts transitions across all workers and rounds up to a whole vector step. Zero disables checkpoints. Intermediate archives go under `models/checkpoints/` and the final policy goes to `models/ppo_breakout_final.zip`. Move prior artifacts before reusing filenames.

Resume with an **additional** budget of 500,000 steps. Missing paths raise an error.

```sh
python train_breakout.py --model models/checkpoints/ppo_breakout_500000_steps.zip --steps 500000 --envs 8
```

For a portable report from your own TensorBoard run, pass one run folder. Open the resulting HTML locally or share it as one file.

```sh
python export_metrics.py logs/PPO_1 --output reports/training.html --preview reports/reward.svg
tensorboard --logdir logs
```

### Compare saved policies

Repeat `--model` in baseline-first order. The first episode uses the supplied seed and each successive episode increments it by one. Every checkpoint receives the same sequence. Both policy sampling and the environment reset are seeded. Hardware and library changes may still affect results.

```sh
python headless_evaluation.py --model models/checkpoints/ppo_breakout_250000_steps.zip --model models/ppo_breakout_final.zip --episodes 100 --seed 101 --output reports/comparison.json
```

Choose **Open evaluation JSON** in the explorer. Each checkpoint includes a SHA-256 fingerprint, training step count and episode records with seed, score, step count and truncation status. The explorer recomputes statistics from these records and checks seed alignment. A win requires a strictly higher score on the same seed.

For the original single-checkpoint workflow, omit the second model. Use `--verbose` to print every episode. Actions are sampled by default. `--deterministic` chooses the most likely action, which can affect how often the policy restarts after losing a life.

```sh
python headless_evaluation.py --model models/ppo_breakout_final.zip --episodes 100 --verbose
python watch_breakout.py --model models/ppo_breakout_final.zip --episodes 5
```

### Training configuration

| Parameter | Original run |
| --- | ---: |
| Learning rate | 0.00025 |
| Rollout steps per worker | 128 |
| Parallel workers | 8 |
| Minibatch size | 256 |
| PPO epochs | 4 |
| Discount | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.1 |
| Entropy coefficient | 0.01 |

### Tests

The Python tests use controlled observations and mock checkpoints, so they do not start training or load saved weights. The report tests use the built-in Node.js test runner.

```sh
python -m unittest discover -s tests -v
node --test tests/dashboard.test.cjs
```

## Resources

[Stable Baselines3](https://stable-baselines3.readthedocs.io/) · [PPO paper](https://arxiv.org/abs/1707.06347) · [Gymnasium Atari environments](https://gymnasium.farama.org/environments/atari/)

## License

MIT
