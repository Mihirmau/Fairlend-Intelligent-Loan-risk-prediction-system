# FairLend V2 XAI Integration (DiCE + EBM)

Branch: `feature/xai`, based on `feature/ml-model-training` from
`https://github.com/Mihirmau/Fairlend-Intelligent-Loan-risk-prediction-system`.

## Status

- Existing local FairLend DiCE and EBM work in `Fairlend-Backend` is preserved and untouched.
- V2 schema, preprocessing, model metadata and the trained XGBoost pipeline are integrated.
- DiCE works with the real saved V2 XGBoost model (`models/fairlend_xgboost.joblib`).
- EBM retraining is **blocked by missing V2 data files**:
  - `data/raw/Loan_default.csv`
  - `data/processed/clean.csv`
  - `data/processed/train.csv`
  - `data/processed/test.csv`
- The old `Loan_Default.csv` dataset was not used for training.
- No EBM V2 metrics are reported because no EBM V2 model was trained.

## V2 schema

- Target: `Default` (0 = non-default, 1 = default)
- Identifier: `LoanID`
- 16 predictive features: 9 numeric, 7 categorical
- Stored XGBoost threshold: `0.17461`
- V2 split metadata: 255,347 rows, 204,277 train / 51,070 test, stratified, random_state 42

Feature mapping, categories, ranges, mutable and immutable constraints are in
`configs/counterfactual_policy.json` and `configs/ebm_policy.json`. Both files follow
`docs/input_schema.json` and `models/model_metadata.json`.

## DiCE integration

`src/dice_engine.py` provides:

- `load_model("xgboost")` for the saved V2 XGBoost pipeline.
- `load_model("ebm")` for `models/ebm_v2.joblib` after EBM retraining.
- Dynamic use of each model's stored decision threshold.
- Actionable features: `Income`, `LoanAmount`, `CreditScore`, `MonthsEmployed`, `DTIRatio`, `LoanTerm`.
- Restricted features: `Age` and `MaritalStatus` are sensitive; other model features are immutable or historical.
- 3 to 5 counterfactual scenarios per request (default 3).
- Each candidate is re-validated with the same model: schema, bounds, direction, restricted/sensitive features, below threshold, and risk reduction.
- Response includes original risk, revised risk, changed features, risk reduction and feasibility checks.

Run a demo against the real V2 XGBoost model:

```bash
pip install -r requirements-xai.txt
python src/run_counterfactuals.py --model xgboost --demo --output reports/counterfactual/sample_xgboost_counterfactuals.json
```

The sample output is in `reports/counterfactual/sample_xgboost_counterfactuals.json`.
The response JSON shape is in `docs/xai_output_schema.json`.

## EBM retraining protocol

`src/train_ebm.py` uses `src/ebm_pipeline.py` and `configs/ebm_policy.json`:

1. Read V2 `data/processed/train.csv` and `data/processed/test.csv`.
2. Split V2 train rows into fit, calibration and threshold-validation splits (random_state 42).
3. Run Optuna CV only on the fit split for `unweighted` and `weighted` EBM candidates.
4. Fit the final EBM on the fit split, fit isotonic calibration on the calibration split, choose the F1 decision threshold on the validation split.
5. Evaluate the held-out V2 test split once and compare with the V2 XGBoost model on the same rows.
6. Save artifacts separately: `models/ebm_v2.joblib`, `models/ebm_v2_metadata.json`, `reports/ebm_v2/*`.

Outputs include global importance, feature-effect curves, interactions and a local explanation.

Restore the missing files, then run:

```bash
python src/preprocessing.py   # only if data/raw/Loan_default.csv is restored
python src/train_ebm.py
# optional: python src/train_ebm.py --trials 4
```

If files are missing, the script writes `reports/ebm_v2/status.json` and exits with code 2.

## V2 XGBoost reference metrics (from `models/model_metadata.json`)

| Metric | Value |
|---|---:|
| Accuracy | 0.7994 |
| Balanced Accuracy | 0.6751 |
| Precision | 0.2927 |
| Recall | 0.5132 |
| F1 | 0.3728 |
| ROC-AUC | 0.7596 |
| PR-AUC | 0.3323 |
| Brier Score | 0.0906 |
| Log Loss | 0.3106 |
| Threshold | 0.17461 |

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover policy/schema matching, real V2 XGBoost prediction, dynamic thresholds,
DiCE scenario validation against the real model, sensitive/restricted feature rejection,
and a synthetic end-to-end EBM pipeline (training, calibration, threshold, explanations, artifacts).
The synthetic EBM test checks compatibility only; it is not a V2 evaluation result.
