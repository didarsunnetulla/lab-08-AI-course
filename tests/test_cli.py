import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lab08_core import InventoryEnv, ShopParams, greedy_policy, run_q_learning
from shoplearn.__main__ import main
from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA


class CommandTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "run.checkpoint.json"

    def cli(self, *args):
        return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                              capture_output=True, text=True, check=False, timeout=30)

    def assert_succeeded(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    def assert_error(self, result, expected):
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(expected, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_fresh_training_matches_reference_table(self):
        settings = {"fee": 200, "days": 241, "seed": 7}
        self.assert_succeeded(self.cli("train", "--fee", settings["fee"],
                                      "--days", settings["days"], "--seed", settings["seed"],
                                      "--out", self.output))
        with patch("lab08_core.greedy_policy", wraps=greedy_policy) as make_policy:
            reference = run_q_learning(ShopParams(order_fixed_cost=settings["fee"]), GAMMA,
                                       settings["days"], settings["seed"], epsilon_greedy, q_update)
        reference_q = make_policy.call_args.args[0]
        reference_bytes = np.ascontiguousarray(reference_q, dtype="<f8").tobytes()
        self.assertEqual(load_checkpoint(self.output).q.tobytes(), reference_q.tobytes())

        result = self.cli("evaluate", self.output)
        self.assert_succeeded(result)
        report = json.loads(result.stdout)
        self.assertEqual(report["q_sha256"], hashlib.sha256(reference_bytes).hexdigest())
        self.assertEqual(report["score"], reference.score)
        self.assertEqual(report["regret"], report["optimum"] - report["score"])
        self.assertEqual(report["policy"], reference.policy.probs.argmax(axis=1).tolist())
        self.assertEqual((report["fee"], report["days_trained"], report["seed"]),
                         (settings["fee"], settings["days"], settings["seed"]))

    def test_compare_reports_all_routes(self):
        result = self.cli("compare", "--fee", 200, "--days", 50, "--n-seeds", 2)
        self.assert_succeeded(result)
        report = json.loads(result.stdout)
        self.assertEqual((report["fee"], report["days"], report["n_seeds"]), (200, 50, 2))
        routes = {row["route"]: row for row in report["routes"]}
        self.assertEqual({name: row["runs"] for name, row in routes.items()},
                         {"order-up-to sweep": 2, "value iteration": 1, "Q-learning": 2})
        self.assertEqual(routes["value iteration"]["regret_mean"], 0)
        for row in routes.values():
            self.assertGreaterEqual(row["score_sd"], 0)

    def test_rejects_invalid_arguments(self):
        required = ("--fee", 0, "--days", 1, "--seed", 0, "--out", self.output)
        for flag, value in (("--fee", -1), ("--days", 0), ("--seed", -1),
                            ("--alpha", 0), ("--half-life", "nan"), ("--epsilon", 2)):
            with self.subTest(flag=flag):
                self.assert_error(self.cli("train", *required, flag, value), flag)
                self.assertFalse(self.output.exists())
        self.assert_error(self.cli("train", "--out", self.output), "required")
        self.assertFalse(self.output.exists())
        self.assert_error(self.cli("compare", "--fee", 0, "--days", 1, "--n-seeds", 1), "--n-seeds")

    def test_evaluate_rejects_missing_and_invalid_checkpoints(self):
        self.assert_error(self.cli("evaluate", self.output), "does not exist")
        for content, error in (("{", "invalid checkpoint"), ('{"version": 42}', "unsupported format"),
                               ('{"version": 1}', "invalid checkpoint")):
            with self.subTest(content=content):
                self.output.write_text(content, encoding="utf-8")
                self.assert_error(self.cli("evaluate", self.output), error)

    def test_resume_matches_uninterrupted_across_episode_boundary(self):
        uninterrupted = self.output.with_name("uninterrupted.checkpoint.json")
        args = ("--fee", 200, "--seed", 7)
        options = ("--alpha", 0.75, "--half-life", "inf", "--epsilon", 0.35)
        self.assert_succeeded(self.cli("train", *args, *options, "--days", 253, "--out", uninterrupted))
        whole_report = self.cli("evaluate", uninterrupted)
        self.assert_succeeded(whole_report)

        for split in (99, 100, 101, 137):
            with self.subTest(split=split):
                self.assert_succeeded(self.cli("train", *args, *options, "--days", split,
                                              "--out", self.output))
                # Alternate between inheriting the settings and repeating them explicitly.
                resume_options = options if split == 100 else ()
                self.assert_succeeded(self.cli("train", *args, *resume_options, "--days", 253 - split,
                                              "--resume", self.output, "--out", self.output))
                report = self.cli("evaluate", self.output)
                self.assert_succeeded(report)
                self.assertEqual(report.stdout, whole_report.stdout)
                self.assertEqual(self.output.read_bytes(), uninterrupted.read_bytes())

    def test_resume_only_steps_new_days(self):
        args = ("train", "--fee", 0, "--seed", 9, "--out", self.output)
        self.assert_succeeded(self.cli(*args, "--days", 173))
        command = ["shoplearn", *map(str, (*args, "--days", 45, "--resume", self.output))]
        with (patch.object(sys, "argv", command),
              patch.object(InventoryEnv, "step", autospec=True, side_effect=InventoryEnv.step) as step):
            self.assertEqual(main(), 0)
        self.assertEqual(step.call_count, 45)
        self.assertEqual(load_checkpoint(self.output).days_trained, 218)

    def test_resume_rejects_mismatched_settings_without_overwriting(self):
        args = ("train", "--fee", 200, "--seed", 7, "--days", 50, "--out", self.output)
        self.assert_succeeded(self.cli(*args))
        original = self.output.read_bytes()
        for flag, value in (("--fee", 0), ("--seed", 8), ("--alpha", 0.8),
                            ("--half-life", "inf"), ("--epsilon", 0.3)):
            with self.subTest(flag=flag):
                self.assert_error(self.cli(*args, "--resume", self.output, flag, value),
                                  f"{flag} does not match")
                self.assertEqual(self.output.read_bytes(), original)

    def test_bad_resume_does_not_create_output(self):
        checkpoint = self.output.with_name("input.checkpoint.json")
        args = ("train", "--fee", 0, "--seed", 0, "--days", 1,
                "--resume", checkpoint, "--out", self.output)
        self.assert_error(self.cli(*args), "does not exist")
        self.assertFalse(self.output.exists())
        for content, error in (("{", "invalid checkpoint"), ('{"version": 42}', "unsupported format")):
            with self.subTest(content=content):
                checkpoint.write_text(content, encoding="utf-8")
                self.assert_error(self.cli(*args), error)
                self.assertFalse(self.output.exists())

    def test_failed_replacement_leaves_existing_checkpoint(self):
        args = ("train", "--fee", 0, "--seed", 0, "--days", 1, "--out", self.output)
        self.assert_succeeded(self.cli(*args))
        original = self.output.read_bytes()
        run = load_checkpoint(self.output)
        run.train(1)
        with patch("shoplearn.checkpoint.os.replace", side_effect=PermissionError("replace denied")):
            with self.assertRaises(PermissionError):
                save_checkpoint(self.output, run)
        self.assertEqual(self.output.read_bytes(), original)
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])
