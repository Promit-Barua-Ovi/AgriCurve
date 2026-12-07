import sys
import unittest
from pathlib import Path
import numpy as np

# Ensure project root and src/ are importable regardless of working directory
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_loader import load_and_validate_csv
from solvers import (
    SingularMatrixError,
    gaussian_elimination_partial_pivoting,
    fit_linear,
    fit_polynomial,
)
from models import (
    fit_exponential,
    fit_power_law,
    fit_logarithmic,
    fit_all_models,
)
from metrics import (
    compute_error_metrics,
    train_validation_split,
    evaluate_prediction_safeguards,
    evaluate_crop_models,
)


class TestAgriCurveEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = ROOT_DIR / "data"
        cls.clean_crops, _ = load_and_validate_csv(cls.data_dir / "synthetic_clean.csv")
        cls.noisy_crops, _ = load_and_validate_csv(cls.data_dir / "synthetic_noisy.csv")
        cls.real_crops, _ = load_and_validate_csv(cls.data_dir / "real_crop_growth.csv")
        cls.edge_crops, cls.edge_warnings = load_and_validate_csv(cls.data_dir / "edge_cases.csv")

    # ------------------------------------------------------------------
    # 1. Core Linear Solver & Polynomial Verification
    # ------------------------------------------------------------------
    def test_gaussian_elimination_exact_system(self):
        # Solve 2x + y - z = 8; -3x - y + 2z = -11; -2x + y + 2z = -3 -> [2, 3, -1]
        M = np.array([[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]])
        b = np.array([8.0, -11.0, -3.0])
        sol = gaussian_elimination_partial_pivoting(M, b)
        np.testing.assert_allclose(sol, np.array([2.0, 3.0, -1.0]), atol=1e-10)

    def test_solver_matches_numpy_polyfit(self):
        wheat = self.noisy_crops["Wheat"]
        d = wheat["day"].to_numpy()
        h = wheat["height_cm"].to_numpy()

        for deg in (1, 2, 3):
            custom = fit_polynomial(d, h, degree=deg)["coeffs"]
            ref = np.polyfit(d, h, deg=deg)[::-1]
            np.testing.assert_allclose(custom, ref, rtol=1e-8, atol=1e-8)

    def test_singular_matrix_detection(self):
        # Duplicate x-values cannot uniquely define a line
        d = np.array([10.0, 10.0, 10.0])
        h = np.array([15.0, 16.0, 17.0])
        with self.assertRaises(SingularMatrixError):
            fit_linear(d, h)

    # ------------------------------------------------------------------
    # 2. Parameter Recovery Across All 5 Curve Models
    # ------------------------------------------------------------------
    def test_clean_parameter_recovery(self):
        # Maize: h(d) = 8.0 * exp(0.048 * d)
        maize = self.clean_crops["Maize"]
        exp_fit = fit_exponential(maize["day"], maize["height_cm"])
        self.assertAlmostEqual(exp_fit["params"]["a"], 8.0, places=3)
        self.assertAlmostEqual(exp_fit["params"]["b"], 0.048, places=4)

        # Rice: h(d) = -35.0 + 34.5 * ln(d)
        rice = self.clean_crops["Rice"]
        log_fit = fit_logarithmic(rice["day"], rice["height_cm"])
        self.assertAlmostEqual(log_fit["params"]["a"], -35.0, places=3)
        self.assertAlmostEqual(log_fit["params"]["b"], 34.5, places=3)

        # Wheat: h(d) = 3.5 + 1.45 * d - 0.008 * d^2
        wheat = self.clean_crops["Wheat"]
        poly_fit = fit_polynomial(wheat["day"], wheat["height_cm"], degree=2)
        np.testing.assert_allclose(
            poly_fit["coeffs"], np.array([3.5, 1.45, -0.008]), atol=1e-3
        )

    def test_power_law_exact_recovery(self):
        d = np.array([5.0, 10.0, 20.0, 30.0, 40.0])
        h = 3.2 * (d ** 0.75)
        pl_fit = fit_power_law(d, h)
        self.assertAlmostEqual(pl_fit["params"]["a"], 3.2, places=6)
        self.assertAlmostEqual(pl_fit["params"]["b"], 0.75, places=6)

    def test_domain_guards_reject_non_positive_inputs(self):
        with self.assertRaises(ValueError):
            fit_logarithmic(np.array([0.0, 10.0, 20.0]), np.array([5.0, 15.0, 25.0]))
        with self.assertRaises(ValueError):
            fit_exponential(np.array([5.0, 10.0, 15.0]), np.array([-2.0, 10.0, 20.0]))
        with self.assertRaises(ValueError):
            fit_power_law(np.array([-1.0, 10.0, 20.0]), np.array([5.0, 15.0, 25.0]))

    # ------------------------------------------------------------------
    # 3. Evaluation Metrics, Validation Split & Safeguards
    # ------------------------------------------------------------------
    def test_metrics_computation(self):
        y_true = np.array([10.0, 20.0, 30.0, 40.0])
        y_pred = np.array([12.0, 18.0, 30.0, 40.0])
        m = compute_error_metrics(y_true, y_pred)
        # Residuals: [-2, +2, 0, 0] -> SSE = 8, RMSE = sqrt(2), MAE = 1.0
        self.assertAlmostEqual(m["SSE"], 8.0, places=6)
        self.assertAlmostEqual(m["RMSE"], np.sqrt(2.0), places=6)
        self.assertAlmostEqual(m["MAE"], 1.0, places=6)
        self.assertAlmostEqual(m["R2"], 1.0 - (8.0 / 500.0), places=6)

    def test_train_validation_split_chronological(self):
        d = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        h = d * 1.5
        split = train_validation_split(d, h, val_ratio=0.2, min_train_points=3)
        self.assertTrue(split["has_validation"])
        self.assertEqual(len(split["train_days"]), 8)
        self.assertEqual(len(split["val_days"]), 2)
        np.testing.assert_array_equal(split["val_days"], np.array([90.0, 100.0]))

    def test_negative_height_prediction_rejected(self):
        # Construct a steeply downward quadratic that predicts negative height at Day 60
        d = np.array([5.0, 10.0, 15.0, 20.0])
        h = np.array([20.0, 35.0, 40.0, 35.0])
        poly_model = fit_polynomial(d, h, degree=2)
        sg = evaluate_prediction_safeguards(poly_model, observed_days=d, target_day=60.0)
        self.assertFalse(sg["is_valid_prediction"])
        self.assertTrue(np.isnan(sg["predicted_height"]))
        self.assertTrue(any("negative height" in w.lower() for w in sg["warnings"]))

    # ------------------------------------------------------------------
    # 4. Edge Cases & Real Dataset End-to-End Integration
    # ------------------------------------------------------------------
    def test_edge_cases_pipeline(self):
        # Data loader should have emitted cleaning warnings
        self.assertGreater(len(self.edge_warnings), 0)

        # SingularCrop has only 1 distinct day -> all models fail gracefully with recorded errors
        sing_df = self.edge_crops["SingularCrop"]
        sing_res = evaluate_crop_models(sing_df["day"], sing_df["height_cm"], poly_degree=2, target_day=60)
        self.assertTrue(sing_res["summary_df"].empty)
        self.assertIsNone(sing_res["best_model_name"])
        self.assertGreater(len(sing_res["model_errors"]), 0)

        # EarlyWindowRice (Days 5-20) must trigger Day-60 extrapolation warning
        early_df = self.edge_crops["EarlyWindowRice"]
        early_res = evaluate_crop_models(early_df["day"], early_df["height_cm"], poly_degree=2, target_day=60)
        best_row = early_res["summary_df"].iloc[0]
        self.assertIn("Extrapolation warning", best_row["Warnings"])

    def test_real_dataset_end_to_end(self):
        for crop_name, df in self.real_crops.items():
            res = evaluate_crop_models(
                df["day"].to_numpy(),
                df["height_cm"].to_numpy(),
                poly_degree=2,
                val_ratio=0.2,
                target_day=60.0,
            )
            self.assertIsNotNone(res["best_model_name"], f"No best model found for {crop_name}")
            best_row = res["summary_df"][res["summary_df"]["Model"] == res["best_model_name"]].iloc[0]
            self.assertGreater(best_row["Full R²"], 0.95)
            # Day 60 is within [10, 60] for real_crop_growth.csv -> no out-of-range warning
            self.assertEqual(best_row["Warnings"], "OK")


if __name__ == "__main__":
    unittest.main(verbosity=2)