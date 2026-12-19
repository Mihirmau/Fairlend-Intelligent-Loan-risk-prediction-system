import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bias_mitigation import (  # noqa: E402
    MitigationEstimator,
    compute_group_reweighing_weights,
    group_values_for,
    load_mitigation_config,
    pareto_frontier,
    policy_compliance,
    split_training_frame,
)
from fairness_engine import load_fairness_policy  # noqa: E402
from recourse_fairness import (  # noqa: E402
    evaluate_applicant_recourse,
    feasible_change_summary,
    generate_local_constrained_candidates,
    get_recourse_policy,
)


class TestReweighingAndSplits(unittest.TestCase):
    def setUp(self):
        self.policy = load_fairness_policy()
        self.config = load_mitigation_config()

    def test_group_labels_for_age_income_and_joint(self):
        frame = pd.DataFrame({"Age": [20, 30, 60], "Income": [30000, 90000, 150000]})
        self.assertEqual(group_values_for(frame, "Age", self.policy).tolist(), ["18-25", "26-35", "56-69"])
        self.assertEqual(
            group_values_for(frame, "Income", self.policy).tolist(),
            ["under_40k", "80k_to_119k", "120k_and_above"],
        )
        self.assertEqual(
            group_values_for(frame, "joint", self.policy).tolist(),
            ["18-25|under_40k", "26-35|80k_to_119k", "56-69|120k_and_above"],
        )

    def test_reweighing_weights_balance_group_label_independence(self):
        groups = pd.Series(["a"] * 8 + ["b"] * 2)
        y = pd.Series([1] * 6 + [0] * 2 + [1] * 1 + [0] * 1)
        weights = compute_group_reweighing_weights(y, groups)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)
        for group in ("a", "b"):
            mask = (groups == group).to_numpy()
            weighted = weights[mask]
            p_pos = float((weighted * y.to_numpy()[mask]).sum() / weighted.sum())
            self.assertAlmostEqual(p_pos, float(y.mean()), places=6)

    def test_reweighing_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            compute_group_reweighing_weights([0, 1], ["a"])

    def test_training_split_uses_training_rows_only_and_is_disjoint(self):
        frame = pd.DataFrame(
            {"Default": [0, 1] * 100, "row_id": list(range(200))}
        )
        fit, cal, thr = split_training_frame(frame, "Default", self.config)
        self.assertEqual(len(fit) + len(cal) + len(thr), len(frame))
        sets = [set(part["row_id"]) for part in (fit, cal, thr)]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertAlmostEqual(len(fit) / len(frame), 0.65, delta=0.02)
        self.assertAlmostEqual(len(cal) / len(frame), 0.15, delta=0.02)


class TestMitigationEstimator(unittest.TestCase):
    def test_xgboost_estimator_accepts_sample_weight_and_predicts_probabilities(self):
        rng = np.random.default_rng(42)
        n = 240
        frame = pd.DataFrame(
            {
                "Age": rng.integers(18, 69, n),
                "Income": rng.integers(15000, 150000, n),
                "Education": rng.choice(["Bachelor's", "High School", "PhD"], n),
            }
        )
        y = (frame["Age"] > 45).astype(int).to_numpy()
        estimator = MitigationEstimator(
            model_kind="xgboost",
            input_features=["Age", "Income", "Education"],
            numeric_features=["Age", "Income"],
            categorical_features=["Education"],
            params={"n_estimators": 10, "max_depth": 2, "learning_rate": 0.2},
            random_state=42,
        )
        weights = compute_group_reweighing_weights(y, np.where(y == 1, "a", "b"))
        estimator.fit(frame, y, sample_weight=weights)
        probabilities = estimator.predict_proba(frame.head(5))
        self.assertEqual(probabilities.shape, (5, 2))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
        self.assertEqual(estimator.predict(frame.head(5)).shape, (5,))


class TestParetoAndPolicyCompliance(unittest.TestCase):
    def test_pareto_frontier_removes_dominated_candidates(self):
        candidates = [
            {"candidate_id": "a", "roc_auc": 0.80, "worst_disparity": 0.30, "worst_calibration_error": 0.02},
            {"candidate_id": "b", "roc_auc": 0.75, "worst_disparity": 0.10, "worst_calibration_error": 0.02},
            {"candidate_id": "c", "roc_auc": 0.79, "worst_disparity": 0.32, "worst_calibration_error": 0.03},
            {"candidate_id": "d", "roc_auc": 0.70, "worst_disparity": 0.12, "worst_calibration_error": 0.04},
        ]
        frontier = {row["candidate_id"] for row in pareto_frontier(candidates)}
        self.assertEqual(frontier, {"a", "b"})

    def test_policy_compliance_never_relaxes_thresholds(self):
        policy = load_fairness_policy()
        metrics = {
            "demographic_parity_difference": 0.05,
            "disparate_impact_ratio": 0.95,
            "equal_opportunity_difference": 0.05,
            "equalized_odds_difference": 0.2,
            "calibration_bias_gap": 0.01,
            "max_group_calibration_error": 0.01,
        }
        result = {
            "attributes": {
                "Age": {"metrics": metrics},
                "Income": {"metrics": metrics},
            }
        }
        compliance = policy_compliance(result, policy)
        self.assertFalse(compliance["all_policy_thresholds_satisfied"])
        self.assertEqual(compliance["breach_count"], 2)
        self.assertTrue(compliance["thresholds_unchanged"])


if __name__ == "__main__":
    unittest.main()


class _FakeModel:
    def __init__(self, probability, threshold=0.5):
        self.probability = probability
        self.threshold = threshold
        self.input_features = [
            "Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed",
            "NumCreditLines", "InterestRate", "LoanTerm", "DTIRatio",
            "Education", "EmploymentType", "MaritalStatus", "HasMortgage",
            "HasDependents", "LoanPurpose", "HasCoSigner",
        ]
        self.numeric_features = [
            "Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed",
            "NumCreditLines", "InterestRate", "LoanTerm", "DTIRatio",
        ]
        self.categorical_features = [
            "Education", "EmploymentType", "MaritalStatus", "HasMortgage",
            "HasDependents", "LoanPurpose", "HasCoSigner",
        ]

    def predict_proba(self, frame):
        p = np.full(len(frame), self.probability, dtype=float)
        return np.column_stack([1.0 - p, p])


class TestRecourseImprovements(unittest.TestCase):
    def setUp(self):
        self.policy = load_fairness_policy()
        self.recourse = get_recourse_policy(self.policy)
        self.cf_policy = json.loads(
            (ROOT / "configs" / "counterfactual_policy.json").read_text(encoding="utf-8")
        )
        self.applicant = {
            "Age": 35,
            "Income": 50000,
            "LoanAmount": 100000,
            "CreditScore": 550,
            "MonthsEmployed": 24,
            "NumCreditLines": 2,
            "InterestRate": 12.5,
            "LoanTerm": 48,
            "DTIRatio": 0.6,
            "Education": "Bachelor's",
            "EmploymentType": "Full-time",
            "MaritalStatus": "Single",
            "HasMortgage": "No",
            "HasDependents": "No",
            "LoanPurpose": "Home",
            "HasCoSigner": "No",
        }

    def test_local_search_candidates_respect_realistic_constraints_and_sensitive_features(self):
        candidates = generate_local_constrained_candidates(
            self.applicant, self.recourse, self.cf_policy
        )
        self.assertGreater(len(candidates), 0)
        for modified in candidates:
            self.assertNotIn("Age", modified)
            self.assertNotIn("MaritalStatus", modified)
            self.assertTrue(set(modified).issubset(set(self.cf_policy["actionable_features"])))
            feasible, details = feasible_change_summary(
                self.applicant, modified, self.recourse, self.cf_policy
            )
            self.assertTrue(feasible, details.get("violations"))
            self.assertLessEqual(details["estimated_months"], self.recourse["time_constraint_months"])

    def test_recourse_sample_policy_is_at_least_100_per_group(self):
        self.assertGreaterEqual(int(self.recourse["sample_per_group"]), 100)

    def test_infeasible_bounds_probe_is_inconclusive_not_proven_absence(self):
        model = _FakeModel(probability=0.9, threshold=0.5)
        with mock.patch("recourse_fairness.generate_counterfactuals") as patched:
            patched.return_value = {"status": "no_feasible_counterfactual", "scenarios": []}
            with mock.patch("recourse_fairness.generate_local_constrained_candidates") as local:
                local.return_value = []
                result = evaluate_applicant_recourse(
                    model,
                    self.applicant,
                    {"features": model.input_features},
                    self.cf_policy,
                    self.recourse,
                    self.policy,
                )
        self.assertEqual(result["status"], "inconclusive_search")
        self.assertFalse(result["available"])
        self.assertNotIn("proven_absence", result["status"])

    def test_feasible_probe_but_failed_search_is_unsuccessful(self):
        model = _FakeModel(probability=0.9, threshold=0.5)
        with mock.patch("recourse_fairness.generate_counterfactuals") as patched:
            patched.return_value = {"status": "no_feasible_counterfactual", "scenarios": []}
            with mock.patch("recourse_fairness.generate_local_constrained_candidates") as local:
                local.return_value = []
                with mock.patch("recourse_fairness._predict_probabilities_batch") as batch:
                    # Probe infeasible, then a local candidate would be feasible; no candidates remain.
                    batch.return_value = [0.9]
                    result = evaluate_applicant_recourse(
                        model,
                        self.applicant,
                        {"features": model.input_features},
                        self.cf_policy,
                        self.recourse,
                        self.policy,
                    )
        self.assertEqual(result["status"], "inconclusive_search")
        # Now make probe feasible (below threshold) with no scenarios.
        with mock.patch("recourse_fairness.generate_counterfactuals") as patched:
            patched.return_value = {"status": "no_feasible_counterfactual", "scenarios": []}
            with mock.patch("recourse_fairness.generate_local_constrained_candidates") as local:
                local.return_value = []
                with mock.patch("recourse_fairness._predict_probabilities_batch") as batch:
                    batch.return_value = [0.2]
                    result = evaluate_applicant_recourse(
                        model,
                        self.applicant,
                        {"features": model.input_features},
                        self.cf_policy,
                        self.recourse,
                        self.policy,
                    )
        self.assertEqual(result["status"], "search_unsuccessful")


class TestMitigationArtifactsRegression(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "reports" / "mitigation" / "mitigation_report.json").exists(),
        "mitigation report has not been generated",
    )
    def test_mitigation_report_structure_thresholds_and_privacy(self):
        report = json.loads(
            (ROOT / "reports" / "mitigation" / "mitigation_report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report["schema_version"], "1.0")
        self.assertTrue(report["thresholds_unchanged"])
        self.assertFalse(report["evaluation_protocol"]["automatic_promotion"])
        self.assertFalse(report["evaluation_protocol"]["fresh_independent_data_available"])
        self.assertIn("roc_auc", report["pareto_objectives"]["maximize"])
        categories = {c["category"] for c in report["candidates"]}
        for expected in ("original", "age_excluded", "reweight", "equalized_odds", "constrained_hpo"):
            self.assertIn(expected, categories)
        for candidate in report["candidates"]:
            self.assertFalse(candidate["automatic_promotion"])
            for key in ("roc_auc", "pr_auc", "f1", "balanced_accuracy", "brier_score", "log_loss"):
                self.assertIn(key, candidate["metrics"])
        text = json.dumps(report)
        self.assertNotIn("LoanID", text)
        self.assertTrue((ROOT / "reports" / "mitigation" / "pareto_frontier.json").exists())
        self.assertTrue((ROOT / "reports" / "mitigation" / "model_comparison.csv").exists())
        self.assertTrue((ROOT / "reports" / "mitigation" / "recourse_improvement.json").exists())
        self.assertTrue((ROOT / "reports" / "mitigation" / "charts" / "performance_fairness_tradeoff.png").exists())

    @unittest.skipUnless(
        (ROOT / "reports" / "mitigation" / "recourse_improvement.json").exists(),
        "recourse improvement report has not been generated",
    )
    def test_recourse_report_has_100_per_group_and_no_proven_absence(self):
        improvement = json.loads(
            (ROOT / "reports" / "mitigation" / "recourse_improvement.json").read_text(encoding="utf-8")
        )
        self.assertEqual(improvement["sample_per_group_after"], 100)
        for model_key in ("xgboost", "ebm"):
            after = improvement["after"][model_key]
            self.assertGreaterEqual(after["sampled_applicants"], 100)
            statuses = after["status_counts"]
            self.assertNotIn("proven_absence_within_policy_bounds", statuses)
            self.assertIn("inconclusive_search", statuses)
            for group in after["groups"].values():
                self.assertLessEqual(group["sample_size"], 100)
            self.assertGreaterEqual(after["sampled_applicants"], 0)

    @unittest.skipUnless(
        (ROOT / "models" / "compat" / "xgboost_compat_metadata.json").exists(),
        "compatibility artifact has not been generated",
    )
    def test_compat_copy_keeps_original_and_matches_predictions(self):
        compat = json.loads(
            (ROOT / "models" / "compat" / "xgboost_compat_metadata.json").read_text(encoding="utf-8")
        )
        self.assertFalse(compat["original_artifact_modified"])
        self.assertTrue(compat["predictions_identical_within_1e-9"])
        self.assertEqual(compat["warnings_after"], 0)
        from dice_engine import load_model

        model, metadata = load_model("xgboost")
        self.assertIn("sklearn_compatibility", metadata)
        self.assertFalse(metadata["sklearn_compatibility"]["original_artifact_modified"])


if __name__ == "__main__":
    unittest.main()
