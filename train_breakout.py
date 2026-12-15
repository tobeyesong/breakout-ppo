#!/usr/bin/env python3
"""Train or resume PPO and optionally save intermediate checkpoints."""
import argparse
from pathlib import Path

import ale_py
import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecTransposeImage
from tqdm import tqdm

from headless_evaluation import ENVIRONMENT, checkpoint_path


class ProgressCallback(BaseCallback):
    """Count transitions across all workers, including when resuming."""

    def _on_training_start(self):
        self.start_step = self.model.num_timesteps
        self.pbar = tqdm(total=self.locals["total_timesteps"] - self.start_step,
                         desc="Training", unit="steps")

    def _on_step(self):
        completed = min(self.num_timesteps - self.start_step, self.pbar.total)
        self.pbar.update(completed - self.pbar.n)
        return True

    def _on_training_end(self):
        self.pbar.close()


def train(model_path=None, total_timesteps=10_000_000, n_envs=8, *, seed=42, checkpoint_every=0):
    """The step budget is additional to any timesteps in the saved model."""
    if total_timesteps < 1 or n_envs < 1 or checkpoint_every < 0:
        raise ValueError("Steps and environments must be positive. Checkpoint interval cannot be negative.")
    if seed < 0 or seed + n_envs > 2**32:
        raise ValueError("Worker seeds must fit in the 32-bit unsigned range.")
    path = checkpoint_path(model_path) if model_path is not None else None
    gym.register_envs(ale_py)
    Path("models").mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_env = make_atari_env(ENVIRONMENT, n_envs=n_envs, seed=seed, vec_env_cls=SubprocVecEnv)
    try:
        train_env = VecFrameStack(train_env, n_stack=4)
        train_env = VecTransposeImage(train_env)
        if path is not None:
            model = PPO.load(path, env=train_env, seed=seed, device=device, tensorboard_log="./logs/")
        else:
            model = PPO(
                "CnnPolicy", train_env, learning_rate=2.5e-4, n_steps=128,
                batch_size=min(256, 128 * n_envs), n_epochs=4, gamma=0.99,
                gae_lambda=0.95, clip_range=0.1, ent_coef=0.01, verbose=1,
                tensorboard_log="./logs/", device=device, seed=seed,
            )

        callbacks = [ProgressCallback()]
        if checkpoint_every:
            # SB3 calls callbacks once per vector step, not once per worker.
            calls = (checkpoint_every + n_envs - 1) // n_envs
            callbacks.append(CheckpointCallback(
                save_freq=calls, save_path="models/checkpoints",
                name_prefix="ppo_breakout", verbose=2,
            ))
        model.learn(total_timesteps=total_timesteps, callback=callbacks,
                    reset_num_timesteps=path is None)
        model.save("models/ppo_breakout_final")
        print("Saved models/ppo_breakout_final.zip")
        return model
    finally:
        train_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Trusted checkpoint to resume")
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save every N transitions, rounded up to a vector step. Zero disables.")
    args = parser.parse_args()
    try:
        train(args.model, args.steps, args.envs, seed=args.seed, checkpoint_every=args.checkpoint_every)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
