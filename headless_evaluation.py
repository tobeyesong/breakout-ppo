#!/usr/bin/env python3
"""Compare trusted PPO checkpoints on a common, recorded sequence of seeds."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median, pstdev

ENVIRONMENT = "BreakoutNoFrameskip-v4"


def evaluate_episodes(model, env, seeds, seed_rng, *, deterministic=False, verbose=False):
    """Run complete episodes. Re-seed both policy sampling and the emulator."""
    episodes = []
    for seed in seeds:
        seed_rng(seed)
        obs, _ = env.reset(seed=seed)
        score = 0.0
        steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            score += float(reward)
            steps += 1
            if terminated or truncated:
                break
        episodes.append({"seed": seed, "score": score, "steps": steps, "truncated": bool(truncated)})
        if verbose:
            print(f"Seed {seed}  |  score {score:g}  |  steps {steps}")
    return episodes


def summarize(episodes):
    scores = [episode["score"] for episode in episodes]
    return {
        "avg_score": mean(scores),
        "std_score": pstdev(scores),
        "median_score": median(scores),
        "min_score": min(scores),
        "max_score": max(scores),
        "avg_steps": mean(episode["steps"] for episode in episodes),
        "scores": scores,
    }


def seed_range(seed, episodes):
    if episodes < 1 or seed < 0 or seed + episodes > 2**32:
        raise ValueError("Use at least one episode and seeds within 0 to 4294967295.")
    return range(seed, seed + episodes)


def checkpoint_path(model_path):
    path = Path(model_path)
    if not path.is_file() and path.suffix != ".zip":
        path = Path(str(path) + ".zip")
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {path}")
    return path


def evaluate_agent(model_path, num_episodes=100, verbose=False, *, seed=42, deterministic=False):
    """Evaluate one local checkpoint. Only pass models from a trusted source."""
    seeds = seed_range(seed, num_episodes)
    path = checkpoint_path(model_path)

    # Keep report processing and --help independent of the ML runtime.
    import ale_py
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.atari_wrappers import FireResetEnv
    from stable_baselines3.common.utils import set_random_seed

    gym.register_envs(ale_py)
    print(f"Evaluating {path.name} over {num_episodes} episodes")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    model = PPO.load(path, device="auto")
    env = gym.make(ENVIRONMENT, render_mode=None)
    try:
        env = gym.wrappers.AtariPreprocessing(
            env, frame_skip=4, screen_size=84, grayscale_obs=True,
            scale_obs=False, terminal_on_life_loss=False,
        )
        env = gym.wrappers.FrameStackObservation(FireResetEnv(env), 4)
        episodes = evaluate_episodes(
            model, env, seeds, set_random_seed,
            deterministic=deterministic, verbose=verbose,
        )
    finally:
        env.close()

    summary = summarize(episodes)
    print(f"Mean {summary['avg_score']:.2f} ± {summary['std_score']:.2f}  |  "
          f"median {summary['median_score']:.2f}  |  "
          f"range {summary['min_score']:g}–{summary['max_score']:g}  |  "
          f"mean steps {summary['avg_steps']:.2f}")
    return {
        **summary, "checkpoint": path.name, "sha256": digest,
        "training_steps": int(model.num_timesteps), "episodes": episodes,
    }


def benchmark(paths, num_episodes, seed, deterministic=False, verbose=False):
    seed_range(seed, num_episodes)
    checkpoints = [checkpoint_path(path) for path in paths]
    runs = []
    for path in checkpoints:
        run = evaluate_agent(path, num_episodes, verbose, seed=seed, deterministic=deterministic)
        # scores remains part of the original public API. Avoid duplicating it on disk.
        run.pop("scores")
        if runs:
            delta = run["avg_score"] - runs[0]["avg_score"]
            print(f"Mean difference vs. {runs[0]['checkpoint']}  {delta:+.2f}")
        runs.append(run)
    return {
        "schema": "breakout-evaluation-v1", "environment": ENVIRONMENT,
        "seed": seed, "num_episodes": num_episodes,
        "deterministic": deterministic, "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True,
                        help="Trusted checkpoint path. Repeat to compare on identical seeds.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42, help="First episode seed")
    parser.add_argument("--deterministic", action="store_true", help="Choose the most likely action")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", type=Path, help="Write a JSON report for docs/index.html")
    args = parser.parse_args()
    if args.output and args.output.suffix.lower() != ".json":
        parser.error("Use a .json report path.")
    try:
        report = benchmark(args.model, args.episodes, args.seed, args.deterministic, args.verbose)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
