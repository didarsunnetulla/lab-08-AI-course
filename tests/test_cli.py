import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lab08_core import ShopParams, greedy_policy, run_q_learning
from shoplearn.checkpoint import load_checkpoint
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
