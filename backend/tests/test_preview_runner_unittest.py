"""Stdlib unittest verifying the pure-Python controlled ML experiment runner."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestPreviewExperimentRunner(unittest.TestCase):
    def test_deterministic_classification_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            spec_path = tmp_dir / "spec.json"
            out1 = tmp_dir / "out1.json"
            out2 = tmp_dir / "out2.json"

            spec = {
                "template_id": "tabular_classification",
                "dataset_id": "synthetic_benchmark",
                "proposed_approach": "Class-Weighted Tanh MLP",
                "training_config": {"cv_folds": 3, "epochs": 25},
                "random_seed": 42,
            }
            spec_path.write_text(json.dumps(spec), encoding="utf-8")

            for out_path in (out1, out2):
                proc = subprocess.run(
                    [sys.executable, "backend/experiments/preview_runner.py", "--spec", str(spec_path), "--out", str(out_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(proc.returncode, 0)

            r1 = json.loads(out1.read_text(encoding="utf-8"))
            r2 = json.loads(out2.read_text(encoding="utf-8"))

            self.assertEqual(r1["status"], "completed")
            self.assertEqual(r1["random_seed"], 42)
            self.assertEqual(r1["baseline_metrics"], r2["baseline_metrics"])
            self.assertEqual(r1["proposed_metrics"], r2["proposed_metrics"])
            self.assertIn(r1["verdict"], {"supported", "refuted", "inconclusive"})

    def test_deterministic_regression_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            spec_path = tmp_dir / "spec_reg.json"
            out_path = tmp_dir / "out_reg.json"

            spec = {
                "template_id": "tabular_regression",
                "dataset_id": "diabetes_reg",
                "proposed_approach": "Gradient Boosted Regression Stumps",
                "training_config": {"cv_folds": 3, "epochs": 30},
                "random_seed": 42,
            }
            spec_path.write_text(json.dumps(spec), encoding="utf-8")

            proc = subprocess.run(
                [sys.executable, "backend/experiments/preview_runner.py", "--spec", str(spec_path), "--out", str(out_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)
            res = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(res["status"], "completed")
            self.assertIn("rmse", res["baseline_metrics"])
            self.assertIn("rmse", res["proposed_metrics"])


if __name__ == "__main__":
    unittest.main()
