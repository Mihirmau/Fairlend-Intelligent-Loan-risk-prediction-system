import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fairness_engine import (  # noqa: E402
    FairnessConfigError,
    assess_model_fairness,
    assign_groups,
    compute_fairness_metrics,
    flag_disparities,
    load_fairness_policy,
    validate_fairness_policy,
)
from recourse_fairness import (  # noqa: E402
    RecourseConfigError,
    feasible_change_summary,
    get_recourse_policy,
)


class TestFairnessPolicy(unittest.TestCase):
    def test_policy_loads_with_required_thresholds_and_groups(self):
        policy = load_fairness_policy()
        self.assertEqual(policy["favourable_outcome"], "non_default")
        self.assertIn("Age", policy["sensitive_attributes"])
        self.assertIn("Income", policy["sensitive_attributes"])
        self.assertGreaterEqual(len(policy["sensitive_attributes"]["Age"]["groups"]), 2)
        self.assertGreaterEqual(len(policy["sensitive_attributes"]["Income"]["groups"]), 2)
        for key in [
            "demographic_parity_difference_max",
            "disparate_impact_ratio_min",
            "equal_opportunity_difference_max",
            "equalized_odds_difference_max",
            "calibration_bias_gap_max",
        ]:
            self.assertIn(key, policy["thresholds"])

    def test_invalid_policy_is_rejected(self):
        policy = load_fairness_policy()
        broken = copy.deepcopy(policy)
        broken["favourable_outcome"] = "default"
        with self.assertRaises(FairnessConfigError):
            validate_fairness_policy(broken)
        broken = copy.deepcopy(policy)
        broken["sensitive_attributes"]["Age"]["groups"] = []
        with self.assertRaises(FairnessConfigError):
            validate_fairness_policy(broken)

    def test_missing_recourse_block_is_rejected(self):
        policy = copy.deepcopy(load_fairness_policy())
        del policy["recourse"]
        with self.assertRaises(RecourseConfigError):
            get_recourse_policy(policy)

    def test_group_assignment_does_not_fabricate_values(self):
        policy = load_fairness_policy()
        labels = assign_groups(
            [18, 25, 26, 69, None, -1],
            policy["sensitive_attributes"]["Age"]["groups"],
        )
        self.assertEqual(
            labels.tolist(),
            ["18-25", "18-25", "26-35", "56-69", "unclassified", "unclassified"],
        )


class TestFairnessMetrics(unittest.TestCase):
    def setUp(self):
        self.policy = load_fairness_policy()
        self.policy = copy.deepcopy(self.policy)
        self.policy["bootstrap_samples"] = 20
        self.policy["min_group_size"] = 5

    def _data(self):
        # Group a: all non-default, predicted non-default.
        # Group b: all default, predicted default.
        y = np.array([0] * 20 + [1] * 20)
        probs = np.array([0.1] * 20 + [0.9] * 20)
        groups = pd.Series(["a"] * 20 + ["b"] * 20)
        return y, probs, groups

    def test_favourable_outcome_is_non_default(self):
        y, probs, groups = self._data()
        result = compute_fairness_metrics(y, probs, groups, "Age", self.policy)
        groups_out = result["groups"]
        self.assertAlmostEqual(groups_out["a"]["selection_rate_favourable"], 1.0)
        self.assertAlmostEqual(groups_out["b"]["selection_rate_favourable"], 0.0)
        self.assertAlmostEqual(groups_out["a"]["true_positive_rate_favourable"], 1.0)
        self.assertIsNone(groups_out["b"]["true_positive_rate_favourable"])
        metrics = result["metrics"]
        self.assertAlmostEqual(metrics["demographic_parity_difference"], 1.0)
        self.assertAlmostEqual(metrics["disparate_impact_ratio"], 0.0)
        # Group b has no true non-default rows, so TPR-based metrics are undefined.
        self.assertIsNone(metrics["equal_opportunity_difference"])
        self.assertIsNone(metrics["equalized_odds_difference"])
        self.assertTrue(any(w["type"] == "single_class_group" for w in result["warnings"]))
        flag_metrics = {flag["metric"] for flag in result["flags"]}
        self.assertEqual(
            flag_metrics,
            {
                "demographic_parity_difference",
                "disparate_impact_ratio",
                "calibration_bias_gap",
                "max_group_calibration_error",
            },
        )
        self.assertIn("sample_size", groups_out["a"])
        self.assertIn("aggregate", result["confidence_intervals"])

    def test_insufficient_group_gets_warning_and_is_excluded(self):
        y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
        probs = np.array([0.1, 0.2, 0.8, 0.9, 0.1, 0.2, 0.8, 0.9])
        groups = pd.Series(["a"] * 5 + ["b"] * 3)
        result = compute_fairness_metrics(y, probs, groups, "Age", self.policy)
        self.assertTrue(result["groups"]["b"]["insufficient_data"])
        warning_types = [w["type"] for w in result["warnings"]]
        self.assertIn("insufficient_data", warning_types)
        self.assertIn("insufficient_groups", warning_types)
        self.assertIsNone(result["metrics"]["demographic_parity_difference"])

    def test_metric_frame_used_for_group_rates(self):
        y = np.array([0] * 20 + [1] * 20)
        probs = np.array([0.1] * 20 + [0.9] * 20)
        groups = pd.Series(["a"] * 20 + ["b"] * 20)
        result = compute_fairness_metrics(y, probs, groups, "Age", self.policy)
        self.assertAlmostEqual(result["groups"]["a"]["accuracy"], 1.0)
        self.assertAlmostEqual(result["groups"]["b"]["accuracy"], 1.0)

    def test_flag_disparities_respects_thresholds(self):
        metrics = {
            "demographic_parity_difference": 0.2,
            "disparate_impact_ratio": 0.6,
            "equal_opportunity_difference": 0.01,
            "equalized_odds_difference": 0.02,
            "calibration_bias_gap": 0.01,
            "max_group_calibration_error": 0.01,
        }
        flags = flag_disparities(metrics, self.policy, "Age")
        names = {flag["metric"] for flag in flags}
        self.assertEqual(names, {"demographic_parity_difference", "disparate_impact_ratio"})

    def test_assess_model_fairness_handles_missing_attribute_honestly(self):
        policy = copy.deepcopy(self.policy)
        policy["sensitive_attributes"]["Race"] = {
            "source": "Race",
            "groups": [{"label": "a", "min": 0, "max": 1}],
        }
        frame = pd.DataFrame({"Age": [20, 30, 40, 50, 60] * 8})
        y = np.array([0, 1] * 20)
        probs = np.linspace(0.1, 0.9, 40)
        result = assess_model_fairness("m", y, probs, frame, 0.5, policy)
        self.assertIn("Age", result["attributes"])
        self.assertNotIn("Race", result["attributes"])
        self.assertTrue(any(w["type"] == "attribute_unavailable" for w in result["warnings"]))


class TestRealisticRecourseConstraints(unittest.TestCase):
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

    def test_realistic_changes_are_feasible_with_normalized_cost(self):
        feasible, details = feasible_change_summary(
            self.applicant,
            {"Income": 60000, "MonthsEmployed": 36},
            self.recourse,
            self.cf_policy,
        )
        self.assertTrue(feasible)
        self.assertGreaterEqual(details["normalized_cost"], 0.0)
        self.assertLessEqual(details["normalized_cost"], 1.0)
        self.assertLessEqual(details["estimated_months"], 24)

    def test_unrealistic_income_or_employment_changes_are_rejected(self):
        feasible, details = feasible_change_summary(
            self.applicant, {"Income": 140000}, self.recourse, self.cf_policy
        )
        self.assertFalse(feasible)
        self.assertTrue(any("Income" in v for v in details["violations"]))
        feasible, details = feasible_change_summary(
            self.applicant, {"MonthsEmployed": 90}, self.recourse, self.cf_policy
        )
        self.assertFalse(feasible)
        self.assertTrue(any("MonthsEmployed" in v for v in details["violations"]))
        feasible, details = feasible_change_summary(
            self.applicant, {"CreditScore": 800}, self.recourse, self.cf_policy
        )
        self.assertFalse(feasible)
        self.assertTrue(any("CreditScore" in v for v in details["violations"]))

    def test_sensitive_attribute_change_is_never_feasible(self):
        feasible, details = feasible_change_summary(
            self.applicant, {"Age": 25}, self.recourse, self.cf_policy
        )
        self.assertFalse(feasible)
        self.assertTrue(details["violations"])


class TestFairnessArtifactsRegression(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "reports" / "fairness" / "fairness_assessment.json").exists(),
        "fairness assessment has not been generated",
    )
    def test_generated_fairness_reports_are_structured_and_private(self):
        assessment = json.loads(
            (ROOT / "reports" / "fairness" / "fairness_assessment.json").read_text(encoding="utf-8")
        )
        self.assertEqual(assessment["schema_version"], "1.0")
        for model_key in ["xgboost", "ebm", "age_excluded_xgboost", "age_excluded_ebm"]:
            self.assertIn(model_key, assessment["models"])
            model = assessment["models"][model_key]
            for attribute in ["Age", "Income"]:
                attr = model["fairness"][attribute]
                self.assertIn("sample_size", next(iter(attr["groups"].values())))
                self.assertIn("confidence_intervals", attr)
                self.assertIn("warnings", attr)
                self.assertIn("metrics", attr)
        self.assertIn("recourse_fairness", assessment)
        self.assertIn("age_sensitivity", assessment)
        self.assertIn("recommendations", assessment)
        self.assertFalse(assessment["integration"]["backend"]["model_promotion_automatic"])
        # No raw applicant record dumps in committed reports.
        text = json.dumps(assessment)
        self.assertNotIn("LoanID", text)
        self.assertTrue((ROOT / "docs" / "FAIRNESS_ASSESSMENT.md").exists())
        self.assertTrue((ROOT / "docs" / "fairness_output_schema.json").exists())
        self.assertTrue((ROOT / "reports" / "fairness" / "fairness_summary.json").exists())

    @unittest.skipUnless(
        (ROOT / "models" / "age_excluded_xgboost.joblib").exists()
        and (ROOT / "models" / "age_excluded_ebm.joblib").exists(),
        "Age-excluded experimental models are not present",
    )
    def test_age_excluded_artifacts_exclude_age_and_keep_originals(self):
        from age_sensitivity import load_age_excluded_models

        experimental = load_age_excluded_models()
        for key in ["age_excluded_xgboost", "age_excluded_ebm"]:
            model, metadata = experimental[key]
            self.assertNotIn("Age", model.input_features)
            self.assertNotIn("Age", metadata["features"])
        original_meta = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
        self.assertIn("Age", original_meta["features"])
        self.assertTrue((ROOT / "models" / "fairlend_xgboost.joblib").exists())
        self.assertTrue((ROOT / "models" / "ebm_v2.joblib").exists())


if __name__ == "__main__":
    unittest.main()
