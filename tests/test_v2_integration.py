import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_engine import (  # noqa: E402
    CounterfactualConfigError,
    CounterfactualInputError,
    CounterfactualNotApplicable,
    XGBoostPipelineModel,
    _feature_plan,
    _validate_and_score_candidate,
    generate_counterfactuals,
    load_model,
    load_policy,
)
from ebm_pipeline import load_policy as load_ebm_policy, train_v2_ebm  # noqa: E402

LOW_RISK_APPLICANT = {
    "Age": 35,
    "Income": 50000,
    "LoanAmount": 100000,
    "CreditScore": 650,
    "MonthsEmployed": 36,
    "NumCreditLines": 2,
    "InterestRate": 12.5,
    "LoanTerm": 36,
    "DTIRatio": 0.4,
    "Education": "Bachelor's",
    "EmploymentType": "Full-time",
    "MaritalStatus": "Single",
    "HasMortgage": "No",
    "HasDependents": "No",
    "LoanPurpose": "Home",
    "HasCoSigner": "No",
}

HIGH_RISK_APPLICANT = {
    **LOW_RISK_APPLICANT,
    "Income": 15000,
    "LoanAmount": 240000,
    "CreditScore": 320,
    "MonthsEmployed": 0,
    "InterestRate": 24.5,
    "DTIRatio": 0.9,
    "LoanTerm": 60,
    "Education": "High School",
    "EmploymentType": "Unemployed",
}


class TestV2PolicyAndXGBoostIntegration(unittest.TestCase):
    def setUp(self):
        self.schema = json.loads((ROOT / "docs" / "input_schema.json").read_text(encoding="utf-8"))
        self.metadata = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
        self.policy = load_policy()

    def test_counterfactual_policy_matches_v2_schema_and_model(self):
        self.assertEqual(self.policy["outcome_name"], "Default")
        self.assertEqual(set(self.policy["feature_types"]), set(self.schema["features"]))
        self.assertEqual(set(self.policy["feature_types"]), set(self.metadata["features"]))
        for feature in self.metadata["numeric_features"]:
            self.assertEqual(self.policy["feature_types"][feature]["type"], "numeric")
        for feature in self.metadata["categorical_features"]:
            self.assertEqual(self.policy["feature_types"][feature]["type"], "categorical")
            self.assertEqual(
                self.policy["feature_types"][feature]["categories"],
                self.schema["features"][feature]["training_categories"],
            )
        actionable = set(self.policy["actionable_features"])
        sensitive = set(self.policy["sensitive_attributes"])
        self.assertTrue(actionable.issubset(set(self.metadata["features"])))
        self.assertFalse(actionable & sensitive)
        self.assertNotIn("Age", actionable)
        self.assertNotIn("MaritalStatus", actionable)

    def test_ebm_policy_matches_v2_feature_list(self):
        policy = load_ebm_policy()
        self.assertEqual(policy["target"], "Default")
        self.assertEqual(set(policy["feature_config"]["raw_input_features"]), set(self.metadata["features"]))
        self.assertEqual(set(policy["feature_config"]["numeric_features"]), set(self.metadata["numeric_features"]))
        self.assertEqual(
            set(policy["feature_config"]["categorical_features"]),
            set(self.metadata["categorical_features"]),
        )

    def test_xgboost_adapter_uses_dynamic_threshold(self):
        model, metadata = load_model("xgboost")
        self.assertIsInstance(model, XGBoostPipelineModel)
        self.assertEqual(model.input_features, self.metadata["features"])
        self.assertAlmostEqual(model.threshold, self.metadata["threshold"])
        probabilities = model.predict_proba(pd.DataFrame([LOW_RISK_APPLICANT]))
        self.assertEqual(probabilities.shape, (1, 2))
        self.assertTrue(0.0 <= probabilities[0, 1] <= 1.0)
        probability = float(probabilities[0, 1])

        model.threshold = probability - 0.01
        self.assertEqual(int(model.predict(pd.DataFrame([LOW_RISK_APPLICANT]))[0]), 1)
        model.threshold = probability + 0.01
        self.assertEqual(int(model.predict(pd.DataFrame([LOW_RISK_APPLICANT]))[0]), 0)

    def test_generate_counterfactuals_with_real_xgboost(self):
        model, metadata = load_model("xgboost")
        result = generate_counterfactuals(
            HIGH_RISK_APPLICANT,
            num_counterfactuals=3,
            model=model,
            metadata=metadata,
            policy=self.policy,
        )
        self.assertEqual(result["status"], "counterfactuals_generated")
        self.assertAlmostEqual(result["decision_threshold"], 0.17461, places=10)
        self.assertEqual(result["original_risk"]["predicted_class"], 1)
        self.assertGreaterEqual(
            result["original_risk"]["default_probability"], result["decision_threshold"]
        )
        self.assertEqual(len(result["scenarios"]), 3)
        self.assertEqual([item["rank"] for item in result["scenarios"]], [1, 2, 3])

        restricted = set(self.policy["restricted_features"])
        actionable = set(self.policy["actionable_features"])
        for scenario in result["scenarios"]:
            modified = scenario["modified_attributes"]
            self.assertTrue(modified)
            self.assertTrue(set(modified).issubset(actionable))
            self.assertFalse(set(modified) & restricted)
            self.assertLess(
                scenario["revised_risk"]["default_probability"],
                result["decision_threshold"],
            )
            self.assertEqual(scenario["revised_risk"]["predicted_class"], 0)
            self.assertGreater(scenario["risk_reduction"], 0)
            self.assertAlmostEqual(
                scenario["risk_reduction"],
                result["original_risk"]["default_probability"]
                - scenario["revised_risk"]["default_probability"],
                places=12,
            )
            candidate = {**HIGH_RISK_APPLICANT, **modified}
            expected = float(model.predict_proba(pd.DataFrame([candidate]))[0, 1])
            self.assertAlmostEqual(
                scenario["revised_risk"]["default_probability"], expected, places=12
            )
            self.assertEqual(scenario["changed_features"], list(modified))

    def test_rejects_restricted_and_sensitive_changes(self):
        model, _ = load_model("xgboost")
        feature_plan = _feature_plan(model, self.policy)
        original = {
            feature: feature for feature in feature_plan["inputs"]
        }
        for feature in feature_plan["inputs"]:
            from dice_engine import _normalize_value

            original[feature] = _normalize_value(
                HIGH_RISK_APPLICANT[feature], feature, feature_plan
            )
        original_probability = float(
            model.predict_proba(pd.DataFrame([HIGH_RISK_APPLICANT]))[0, 1]
        )
        scenario, reason = _validate_and_score_candidate(
            {**HIGH_RISK_APPLICANT, "Age": 36},
            original,
            original_probability,
            model,
            feature_plan,
            self.policy,
            model.threshold,
        )
        self.assertIsNone(scenario)
        self.assertTrue(reason.startswith("restricted_features_changed"))

        scenario, reason = _validate_and_score_candidate(
            {**HIGH_RISK_APPLICANT, "LoanAmount": 10000},
            original,
            original_probability,
            model,
            feature_plan,
            self.policy,
            model.threshold,
        )
        self.assertIsNone(scenario)
        self.assertEqual(reason, "not_below_decision_threshold")

    def test_rejects_low_risk_and_incomplete_applicants(self):
        with self.assertRaises(CounterfactualNotApplicable) as context:
            generate_counterfactuals(
                LOW_RISK_APPLICANT,
                num_counterfactuals=3,
                policy=self.policy,
                model_name="xgboost",
            )
        self.assertEqual(context.exception.status_code, 409)

        with self.assertRaises(CounterfactualInputError):
            generate_counterfactuals(
                {**HIGH_RISK_APPLICANT, "Income": None},
                num_counterfactuals=3,
                policy=self.policy,
                model_name="xgboost",
            )

    def test_policy_bounds_are_configurable_and_validated(self):
        broken = copy.deepcopy(self.policy)
        broken["feature_types"]["Age"] = {"type": "numeric", "dtype": "int", "precision": 0}
        broken["actionable_features"]["Age"] = {
            "direction": "any",
            "min": 18,
            "max": 69,
            "cost_weight": 0.1,
        }
        del broken["restricted_features"]["Age"]
        with self.assertRaises(CounterfactualConfigError):
            from dice_engine import _validate_policy

            _validate_policy(broken)


class TestV2TrainedEbmArtifact(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "models" / "ebm_v2.joblib").exists()
        and (ROOT / "models" / "ebm_v2_metadata.json").exists(),
        "trained V2 EBM artifact is not present",
    )
    def test_trained_ebm_loads_scores_and_generates_counterfactuals(self):
        model, metadata = load_model("ebm")
        self.assertEqual(model.input_features, metadata["features"])
        self.assertAlmostEqual(model.threshold, metadata["decision_threshold"], places=12)

        frame = pd.DataFrame([LOW_RISK_APPLICANT, HIGH_RISK_APPLICANT])
        probabilities = model.predict_proba(frame)
        self.assertEqual(probabilities.shape, (2, 2))
        self.assertTrue(np.all(probabilities >= 0.0) and np.all(probabilities <= 1.0))
        predicted = model.predict(frame)
        self.assertEqual(
            list(predicted), [int(p >= model.threshold) for p in probabilities[:, 1]]
        )

        result = generate_counterfactuals(
            HIGH_RISK_APPLICANT,
            num_counterfactuals=3,
            model=model,
            metadata=metadata,
            policy=load_policy(),
        )
        self.assertEqual(result["status"], "counterfactuals_generated")
        self.assertAlmostEqual(
            result["decision_threshold"], metadata["decision_threshold"], places=12
        )
        self.assertGreaterEqual(len(result["scenarios"]), 3)
        self.assertLessEqual(len(result["scenarios"]), 5)
        actionable = set(load_policy()["actionable_features"])
        for scenario in result["scenarios"]:
            modified = scenario["modified_attributes"]
            self.assertTrue(set(modified).issubset(actionable))
            self.assertNotIn("Age", modified)
            self.assertNotIn("MaritalStatus", modified)
            self.assertLess(
                scenario["revised_risk"]["default_probability"],
                result["decision_threshold"],
            )
            candidate = {**HIGH_RISK_APPLICANT, **modified}
            expected = float(model.predict_proba(pd.DataFrame([candidate]))[0, 1])
            self.assertAlmostEqual(
                scenario["revised_risk"]["default_probability"], expected, places=12
            )
        self.assertTrue((ROOT / "models" / "ebm_v2.joblib").exists())
        self.assertTrue((ROOT / "reports" / "ebm_v2" / "model_comparison.json").exists())


class TestV2EbmSyntheticPipeline(unittest.TestCase):
    def _synthetic_data(self, rows, seed):
        rng = np.random.default_rng(seed)
        categories = {
            "Education": ["Bachelor's", "High School", "Master's", "PhD"],
            "EmploymentType": ["Full-time", "Part-time", "Self-employed", "Unemployed"],
            "MaritalStatus": ["Divorced", "Married", "Single"],
            "HasMortgage": ["No", "Yes"],
            "HasDependents": ["No", "Yes"],
            "LoanPurpose": ["Auto", "Business", "Education", "Home", "Other"],
            "HasCoSigner": ["No", "Yes"],
        }
        frame = pd.DataFrame(
            {
                "LoanID": [f"L{seed}-{i}" for i in range(rows)],
                "Age": rng.integers(20, 65, rows),
                "Income": rng.integers(15000, 145000, rows),
                "LoanAmount": rng.integers(5000, 240000, rows),
                "CreditScore": rng.integers(350, 830, rows),
                "MonthsEmployed": rng.integers(0, 110, rows),
                "NumCreditLines": rng.integers(1, 5, rows),
                "InterestRate": np.round(rng.uniform(3.0, 24.0, rows), 2),
                "LoanTerm": rng.choice([12, 24, 36, 48, 60], rows),
                "DTIRatio": np.round(rng.uniform(0.1, 0.85, rows), 2),
            }
        )
        for name, values in categories.items():
            frame[name] = rng.choice(values, rows)
        logit = (
            -2.0
            + frame["LoanAmount"].to_numpy() * 0.00001
            - frame["Income"].to_numpy() * 0.00001
            - (frame["CreditScore"].to_numpy() - 600) * 0.008
            + frame["DTIRatio"].to_numpy() * 2.0
            + frame["InterestRate"].to_numpy() * 0.05
        )
        probability = 1.0 / (1.0 + np.exp(-logit))
        frame["Default"] = rng.binomial(1, probability)
        return frame

    def test_synthetic_ebm_training_calibration_explanations_and_artifacts(self):
        policy = load_ebm_policy()
        policy = copy.deepcopy(policy)
        policy["hpo"]["n_trials_per_strategy"] = 1
        policy["hpo"]["cv_folds"] = 2
        policy["hpo"]["search_space"].update(
            {
                "max_rounds_min": 20,
                "max_rounds_max": 40,
                "max_rounds_step": 20,
                "max_bins": [32],
                "interactions": [0],
                "min_samples_leaf_min": 5,
                "min_samples_leaf_max": 10,
            }
        )
        policy["hpo"]["fixed_params"].update(
            {
                "outer_bags": 1,
                "inner_bags": 0,
                "validation_size": 0.2,
                "early_stopping_rounds": 10,
                "max_leaves": 2,
                "n_jobs": 1,
            }
        )
        policy["split"].update(
            {"development_fraction": 0.4, "calibration_fraction_of_development": 0.5}
        )
        train_df = self._synthetic_data(600, 1)
        test_df = self._synthetic_data(200, 2)

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            result = train_v2_ebm(
                train_df,
                test_df,
                policy,
                report_dir=tmp / "reports",
                model_dir=tmp / "models",
                hpo_trials_override=1,
                compare_xgboost=False,
                write_artifacts=True,
                persist_study=False,
            )
            self.assertIn(result["selected_strategy"], {"unweighted", "weighted"})
            self.assertTrue(0.0 <= result["threshold"] <= 1.0)
            self.assertTrue((tmp / "models" / "ebm_v2.joblib").exists())
            self.assertTrue((tmp / "models" / "ebm_v2_metadata.json").exists())
            self.assertTrue((tmp / "reports" / "model_comparison.json").exists())
            self.assertTrue((tmp / "reports" / "global_explanation.json").exists())
            self.assertTrue((tmp / "reports" / "feature_effect_curves.json").exists())
            self.assertTrue((tmp / "reports" / "interactions.json").exists())
            self.assertTrue((tmp / "reports" / "sample_local_explanation.json").exists())

            model = result["model"]
            self.assertEqual(
                model.input_features,
                list(policy["feature_config"]["raw_input_features"]),
            )
            probabilities = model.predict_proba(pd.DataFrame([LOW_RISK_APPLICANT]))
            self.assertEqual(probabilities.shape, (1, 2))
            self.assertTrue(0.0 <= float(probabilities[0, 1]) <= 1.0)
            self.assertEqual(
                int(model.predict(pd.DataFrame([LOW_RISK_APPLICANT]))[0]),
                int(float(probabilities[0, 1]) >= model.threshold),
            )
            explanations = result["explanations"]
            self.assertGreater(explanations["global"]["feature_count"] if "feature_count" in explanations["global"] else len(explanations["global"]["feature_importance"]), 0)
            self.assertLess(
                explanations["local_example"]["logit_additivity_error"], 1e-6
            )
            metadata = json.loads(
                (tmp / "models" / "ebm_v2_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["target"], "Default")
            self.assertIn("artifact", metadata)


if __name__ == "__main__":
    unittest.main()
