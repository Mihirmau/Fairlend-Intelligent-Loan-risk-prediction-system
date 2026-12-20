# FairLend V2 XAI Integration (DiCE + EBM)

Branch: `feature/xai`, based on `feature/ml-model-training` from
`https://github.com/Mihirmau/Fairlend-Intelligent-Loan-risk-prediction-system`.

## Status

- Existing local FairLend DiCE and EBM work in `Fairlend-Backend` is preserved and untouched.
- V2 schema, preprocessing, model metadata and the trained XGBoost pipeline are integrated.
- V2 dataset (`Loan_default.csv`, 255,347 rows, 18 columns) was validated and preprocessed
  into `data/processed/clean.csv`, `train.csv` (204,277 rows) and `test.csv` (51,070 rows).
  Split rows and distributions match the existing `reports/split_metadata.json`.
- V2 EBM was retrained on the real dataset: unweighted and weighted runs, Optuna HPO,
  isotonic calibration and F1 threshold optimization. Unweighted EBM was selected.
- DiCE works with both the saved V2 XGBoost model and the retrained V2 EBM model.
- EBM local and global explanations, feature importance, feature-effect curves and
  interactions are generated as visualization-ready JSON.
- Dataset raw/processed files stay git-ignored and are not committed.

## V2 schema

- Target: `Default` (0 = non-default, 1 = default)
- Identifier: `LoanID`
- 16 predictive features: 9 numeric, 7 categorical
- Stored XGBoost threshold: `0.17461`
- EBM threshold: `0.16936671575846837`
- V2 split: 255,347 rows, 204,277 train / 51,070 test, stratified, random_state 42
- Class balance: 88.39% non-default, 11.61% default

Feature mapping, categories, ranges, mutable and immutable constraints are in
`configs/counterfactual_policy.json` and `configs/ebm_policy.json`. Both files follow
`docs/input_schema.json` and `models/model_metadata.json`.

## Retraining (reproducible)

```bash
python src/preprocessing.py   # reads data/raw/Loan_default.csv, writes data/processed/
python src/train_ebm.py       # HPO, calibration, threshold, test evaluation, explanations
```

Data files are git-ignored. Copy the archive `Loan_default.csv` to
`data/raw/Loan_default.csv` before running preprocessing.

## Model comparison (same held-out V2 test set, 51,070 rows)

Values come from `reports/ebm_v2/model_comparison.json`. XGBoost was scored on the same
test rows and reproduced the stored metrics in `models/model_metadata.json`.

| Metric | V2 XGBoost | V2 EBM (selected) | EBM - XGBoost |
|---|---:|---:|---:|
| Accuracy | 0.7994 | 0.8009 | +0.0015 |
| Balanced Accuracy | 0.6751 | 0.6777 | +0.0026 |
| Precision | 0.2927 | 0.2958 | +0.0031 |
| Recall | 0.5132 | 0.5173 | +0.0040 |
| F1 | 0.3728 | 0.3764 | +0.0036 |
| ROC-AUC | 0.7596 | 0.7603 | +0.0007 |
| PR-AUC | 0.3323 | 0.3243 | -0.0079 |
| Brier Score | 0.0906 | 0.0905 | -0.0001 |
| Log Loss | 0.3106 | 0.3150 | +0.0044 |
| Threshold | 0.17461 | 0.16937 | - |

EBM candidate validation (validation split inside `train.csv`):

| Strategy | Optuna trials | Validation ROC-AUC | Brier | Threshold |
|---|---:|---:|---:|---:|
| unweighted (selected) | 4 | 0.75713 | 0.09074 | 0.16937 |
| weighted | 4 | 0.75676 | 0.09084 | 0.19779 |

Calibration: isotonic on a 30,642-row calibration split. Brier before `0.09064`,
after `0.09074`. Test Brier is `0.09049`.

Leakage controls: stateless preprocessing, HPO cross-validation on the fit split only,
calibration on the calibration split only, threshold selection on the validation split
only, test split scored once after all choices are fixed.

## DiCE integration

`src/dice_engine.py` provides:

- `load_model("xgboost")` for `models/fairlend_xgboost.joblib`.
- `load_model("ebm")` for `models/ebm_v2.joblib`.
- Dynamic use of each model's stored decision threshold.
- Actionable features: `Income`, `LoanAmount`, `CreditScore`, `MonthsEmployed`, `DTIRatio`, `LoanTerm`.
- Restricted features: `Age` and `MaritalStatus` are sensitive; other model features are immutable or historical.
- 3 to 5 counterfactual scenarios per request (default 3).
- Each candidate is re-validated with the same model: schema, bounds, direction, restricted/sensitive features, below threshold, and risk reduction.
- Response includes original risk, revised risk, changed features, risk reduction and feasibility checks.

Sample outputs (demo high-risk applicant, 3 scenarios requested):

| Model | Original risk | Threshold | Scenarios | Rank 1 revised risk | Top changes |
|---|---:|---:|---:|---:|---|
| V2 XGBoost | 0.9309 | 0.17461 | 3 | 0.1609 | Income 82215, LoanAmount 117893, CreditScore 676, MonthsEmployed 112 |
| V2 EBM | 1.0000 | 0.16937 | 3 | 0.1605 | Income 72091, LoanAmount 21896, MonthsEmployed 116 |

- `reports/counterfactual/sample_xgboost_counterfactuals.json`
- `reports/counterfactual/sample_ebm_counterfactuals.json`

Run:

```bash
python src/run_counterfactuals.py --model xgboost --demo --num 3 --output out.json
python src/run_counterfactuals.py --model ebm --input applicant.json --num 3 --output out.json
```

The response JSON shape is in `docs/xai_output_schema.json`.

## EBM explanations

Generated from the selected V2 EBM model (`src/ebm_model.py`, `src/ebm_pipeline.py`):

- `reports/ebm_v2/global_explanation.json`: native EBM term importance and feature importance.
- `reports/ebm_v2/feature_effect_curves.json`: per-feature effect curves (16 features).
- `reports/ebm_v2/interactions.json`: detected interaction terms (2 interactions).
- `reports/ebm_v2/sample_local_explanation.json`: local terms with exact logit additivity
  (additivity error ~8.9e-16), raw and calibrated probabilities, threshold and predicted class.

Top global features (total effect importance): Age 0.5239, InterestRate 0.3765,
Income 0.3708, LoanAmount 0.3472, MonthsEmployed 0.3002. Age is an audit-only sensitive
attribute for counterfactuals; it stays in the EBM inputs to match the V2 XGBoost features.

## Saved artifacts

- `models/ebm_v2.joblib` (sha256 `81d7bf02652b7fff2d82b5dafa14b6f96c5a753332d3fb6dc937a7b2c892974f`)
- `models/ebm_v2_metadata.json`
- `models/fairlend_xgboost.joblib`, `models/model_metadata.json` (unchanged)
- `reports/ebm_v2/`: metrics, validation metrics, candidate validation, best hyperparameters,
  calibration comparison, model comparison CSV/JSON, Optuna trial CSVs, explanations, status,
  training summary
- `reports/counterfactual/`: XGBoost and EBM sample outputs
- `reports/xai_integration_status.json`

Model artifacts are tracked in git so teammates can use them without retraining.

## Backend, frontend and Gemini readiness

- `load_model` and `generate_counterfactuals` give a stable Python interface for the backend.
- Every explanation and counterfactual output is JSON-safe (`to_jsonable`) and follows the
  schema in `docs/xai_output_schema.json`, ready for frontend charts.
- Local explanation terms include per-feature contributions and logit additivity, suitable
  for grounding a Gemini explanation layer. No Gemini code is included in this branch.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover policy/schema matching, real V2 XGBoost prediction, dynamic thresholds,
DiCE scenario validation against the real model, sensitive/restricted feature rejection,
a synthetic end-to-end EBM pipeline (training, calibration, threshold, explanations, artifacts),
and loading and scoring the real retrained V2 EBM artifact with DiCE.

## Dependencies

Install with:

```bash
pip install -r requirements.txt
pip install -r requirements-xai.txt
```

`requirements-xai.txt` pins `dice-ml==0.12`, `interpret==0.7.8`, `optuna>=4.0`, `joblib`,
`numpy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm` and `matplotlib`.

## Fairness and algorithmic recourse (Responsible AI)

- Policy: `configs/fairness_policy.json` (thresholds, Age and Income groups, recourse
  constraints, limitations).
- Engines: `src/fairness_engine.py` (Fairlearn `MetricFrame`, bootstrap CIs, flags),
  `src/recourse_fairness.py` (DiCE-based recourse fairness), `src/age_sensitivity.py`
  (Age-excluded candidates, tuning on training data only).
- Runner: `python src/run_fairness_assessment.py`.
- Outputs: `reports/fairness/fairness_assessment.json`, `fairness_summary.json`,
  `recourse_fairness.json`, `age_sensitivity.json`, `reports/fairness/charts/*.png`.
- Experimental Age-excluded artifacts: `models/age_excluded_xgboost.joblib`,
  `models/age_excluded_ebm.joblib` and their metadata. Originals are unchanged.
- Measured results, definitions, thresholds and limitations: `docs/FAIRNESS_ASSESSMENT.md`.
- Output schema: `docs/fairness_output_schema.json`.
- No Gemini code and no unrelated frontend code were added.

Summary of measured V2 results (held-out test, 51,070 rows): both original models
breach Age and Income parity, impact, opportunity and equalized-odds thresholds, with
small calibration error. Recourse availability gaps were flagged for XGBoost (0.125)
and EBM (0.375); XGBoost robustness (0.75) and EBM cost gap (0.155) were also flagged.
Removing Age lowers Age disparities but costs about 0.05 ROC-AUC and raises Age
calibration bias gap to about 0.15. Recommendations are experiments only; no model
was promoted.

## Bias mitigation and performance optimization phase

- Policy: `configs/mitigation_policy.json`. Engine: `src/bias_mitigation.py`.
  Runner: `python src/run_mitigation_assessment.py --stage all` (stages: train, evaluate, recourse).
- Methods: group-label reweighing (Age, Income, joint) for XGBoost and EBM;
  Fairlearn `ExponentiatedGradient` with `EqualizedOdds` (Age, Income, joint);
  fairness-constrained Optuna HPO with joint reweighing; validation-based calibration
  selection (isotonic / Platt / none) and F1 threshold optimization on training data only.
- Outputs: `reports/mitigation/mitigation_report.json`, `model_comparison.json`,
  `model_comparison.csv`, `pareto_frontier.json`, `recourse_improvement.json` and
  `reports/mitigation/charts/*.png`.
- Experimental artifacts: `models/mitigated/` (14 candidates). Original models unchanged.
- Compatibility copy: `models/compat/fairlend_xgboost_sklearn190.joblib` removes the
  scikit-learn 1.7.2 -> 1.9.0 pickle warning with identical test predictions; the
  original artifact is unchanged.
- MLflow: experiment `fairlend_v2_bias_mitigation`, SQLite store
  `reports/mitigation/mlflow.db` (gitignored).
- Recourse: `configs/fairness_policy.json` now uses 100 predicted-default applicants per
  Age group where available. `src/recourse_fairness.py` adds a batched local constrained
  search, batched robustness, and `inconclusive_search` instead of proven absence.
- Results, trade-off charts, Pareto frontier and limitations: `docs/BIAS_MITIGATION.md`.
- Test-set comparisons are exploratory: the existing test split informed earlier
  development and no unused independent dataset is available. No model is promoted
  automatically and policy thresholds were not relaxed.
