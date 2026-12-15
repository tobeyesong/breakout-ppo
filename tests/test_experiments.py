import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import export_metrics as exporter
import headless_evaluation as evaluation


class EvaluationTest(unittest.TestCase):
    def test_seeds_control_environment_and_policy(self):
        model = Mock()
        model.predict.return_value = (2, None)
        env = Mock()
        env.reset.return_value = ("obs", {})
        env.step.side_effect = [
            ("obs", 1, False, False, {}), ("obs", 4, True, False, {}),
            ("obs", 1, False, True, {}),
        ]
        rng = Mock()
        episodes = evaluation.evaluate_episodes(model, env, [5, 6], rng, deterministic=True)
        self.assertEqual([call.args[0] for call in rng.call_args_list], [5, 6])
        self.assertEqual([call.kwargs["seed"] for call in env.reset.call_args_list], [5, 6])
        model.predict.assert_called_with("obs", deterministic=True)
        self.assertEqual(episodes, [
            {"seed": 5, "score": 5.0, "steps": 2, "truncated": False},
            {"seed": 6, "score": 1.0, "steps": 1, "truncated": True},
        ])
        self.assertEqual(evaluation.summarize(episodes), {
            "avg_score": 3, "std_score": 2, "median_score": 3, "min_score": 1,
            "max_score": 5, "avg_steps": 1.5, "scores": [5, 1],
        })

    def test_invalid_range_and_missing_checkpoint(self):
        for seed, count in [(-1, 1), (1, 0), (2**32 - 1, 2)]:
            with self.assertRaises(ValueError):
                evaluation.seed_range(seed, count)
        with self.assertRaises(FileNotFoundError):
            evaluation.evaluate_agent("missing-file.zip")

    def test_comparison_uses_matching_seeds_and_preserves_api(self):
        with TemporaryDirectory() as folder, patch.object(evaluation, "evaluate_agent") as evaluate:
            paths = [Path(folder) / f"checkpoint-{i}.zip" for i in range(2)]
            for path in paths:
                path.touch()
            evaluate.side_effect = [
                {"scores": [i], "avg_score": i, "checkpoint": path.name}
                for i, path in enumerate(paths)
            ]
            report = evaluation.benchmark(paths, 1, 17)
            self.assertEqual(report["schema"], "breakout-evaluation-v1")
            self.assertEqual(report["num_episodes"], 1)
            self.assertEqual([call.kwargs["seed"] for call in evaluate.call_args_list], [17, 17])
            self.assertEqual(len(report["runs"]), 2)
            self.assertNotIn("scores", report["runs"][0])

    def test_environment_closes_on_prediction_error(self):
        with TemporaryDirectory() as folder, patch("stable_baselines3.PPO.load") as load, \
                patch("gymnasium.make"), patch("gymnasium.wrappers.AtariPreprocessing"), \
                patch("stable_baselines3.common.atari_wrappers.FireResetEnv"), \
                patch("gymnasium.wrappers.FrameStackObservation") as wrapper:
            path = Path(folder) / "test.zip"
            path.touch()
            wrapper.return_value.reset.return_value = ("obs", {})
            load.return_value.predict.side_effect = RuntimeError("model error")
            with self.assertRaisesRegex(RuntimeError, "model error"):
                evaluation.evaluate_agent(path.with_suffix(""), 1)
            wrapper.return_value.close.assert_called_once()


class ExportTest(unittest.TestCase):
    def test_whitelist_duplicate_steps_and_nonfinite_values(self):
        events = Mock()
        events.Tags.return_value = {"scalars": ["rollout/ep_rew_mean", "private/metadata"]}
        events.Scalars.return_value = [
            SimpleNamespace(step=step, value=value, wall_time=123456789)
            for step, value in [(2, 3.6), (1, 1.7), (2, 2.5), (3, float("inf"))]
        ]
        data = exporter.extract(events)
        self.assertEqual(data, {"reward": [(1, 1.7), (2, 2.5)]})
        events.Scalars.assert_called_once_with("rollout/ep_rew_mean")
        html = exporter.render(data)
        block = html.split('id="scalars" type="application/json">')[1].split("</script>")[0]
        self.assertEqual(json.loads(block), {"reward": [[1, 1.7], [2, 2.5]]})
        self.assertNotIn("123456789", html)
        self.assertNotIn("100-episode evaluation", html)
        self.assertNotIn("341.99 points", html)
        self.assertIn("2.50 final", exporter.preview(data["reward"]))

    def test_reference_evaluation_is_exclusive_to_original_data(self):
        original = exporter.REPORT.read_text(encoding="utf-8")
        series = json.loads(original.split('id="scalars" type="application/json">')[1].split("</script>")[0])
        self.assertEqual(exporter.render(series), original)
        self.assertIn("341.99 points", original)
        self.assertIn(f"{series['reward'][-1][1]:.2f} covers recent episodes", original)
        series["reward"][0][1] += 1
        self.assertNotIn("341.99 points", exporter.render(series))

    def test_insufficient_data(self):
        events = Mock()
        events.Tags.return_value = {"scalars": []}
        with self.assertRaisesRegex(ValueError, "ep_rew_mean"):
            exporter.extract(events)


class TrainingTest(unittest.TestCase):
    def test_vector_checkpoint_interval_and_cleanup(self):
        import train_breakout as train
        with patch.object(train, "make_atari_env"), patch.object(train, "VecFrameStack"), \
                patch.object(train, "VecTransposeImage") as wrapper, patch.object(train, "PPO") as ppo, \
                patch.object(train.Path, "mkdir"):
            train.train(total_timesteps=16, n_envs=8, checkpoint_every=15, seed=11)
            self.assertEqual(ppo.call_args.kwargs["seed"], 11)
            args = ppo.return_value.learn.call_args.kwargs
            self.assertTrue(args["reset_num_timesteps"])
            self.assertEqual(args["callback"][1].save_freq, 2)
            wrapper.return_value.close.assert_called_once()
            ppo.return_value.save.assert_called_once_with("models/ppo_breakout_final")

    def test_resume_preserves_step_count_and_closes_on_error(self):
        import train_breakout as train
        with TemporaryDirectory() as folder, patch.object(train, "make_atari_env"), \
                patch.object(train, "VecFrameStack"), patch.object(train, "VecTransposeImage") as env, \
                patch.object(train, "PPO") as ppo, patch.object(train.Path, "mkdir"):
            path = Path(folder) / "saved.zip"
            path.touch()
            ppo.load.return_value.learn.side_effect = RuntimeError("test failure")
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                train.train(path, total_timesteps=8)
            self.assertFalse(ppo.load.return_value.learn.call_args.kwargs["reset_num_timesteps"])
            env.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
