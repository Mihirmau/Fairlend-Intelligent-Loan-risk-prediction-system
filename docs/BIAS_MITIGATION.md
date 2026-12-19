# Bias Mitigation, Performance Optimization and Recourse Fairness (FairLend V2)

This document describes the final bias mitigation and model optimization phase. It
uses the V2 dataset and the existing trained models. Original artifacts are not
modified. Thresholds in `configs/fairness_policy.json` are unchanged. No model is
automatically promoted.

## 1. Data protocol and evaluation labels

| Stage | Data | Purpose |
|---|---|---|
| Fit split (65% of `train.csv`) | 132,780 rows | Model fitting and reweighing weights |
| Calibration split (15% of `train.csv`) | 30,642 rows | Fit isotonic / Platt calibrator |
| Threshold split (20% of `train.csv`) | 40,855 rows | Choose calibration method and F1 threshold |
| Existing `test.csv` | 51,070 rows | Exploratory comparison of all candidates |

All candidate training, cross-validation, calibration selection and threshold
optimization use `train.csv` only. The existing test split informed earlier
development. No unused independent dataset is available, so all test comparisons
are labelled **exploratory**, not a fresh independent evaluation.

## 2. Mitigation methods

- **Group-label reweighing** for XGBoost and EBM. Weight is
  `P(S=s) * P(Y=y) / P(S=s, Y=y)`, computed on the fit split only and normalized to
  mean 1.0. Separate candidates use Age, Income, and joint Age x Income groups.
- **Fairlearn ExponentiatedGradient with EqualizedOdds** constraints (`eps=0.01`,
  `max_iter=10`) for XGBoost and EBM, on Age, Income, and joint groups. Training uses
  a fixed stratified 50,000-row training subsample to control runtime. The base
  predictor uses each original model tuned operating threshold so the randomized
  classifier keeps useful ranking. Because ExponentiatedGradient is a randomized
  classifier, fairness and binary metrics use **expected rates and the expected
  confusion matrix of the randomized rule**, not a hard cutoff on expected
  probabilities. Ranking and probability scores use the expected positive probability.
- **Fairness-constrained hyperparameter optimization** with Optuna TPE on the fit
  split only (2-fold stratified CV on a 50,000-row training subsample). The objective
  is `roc_auc - 1.5 * max(0, equalized_odds_difference - 0.10) - 0.5 * max(0,
  demographic_parity_difference - 0.10)` on joint groups. The final model uses joint
  reweighing.
- **Calibration and threshold optimization**: isotonic, Platt and none are fit on the
  calibration split. The calibrator with the lowest Brier score on the threshold split
  is selected. The decision threshold maximizes F1 on the threshold split. For
  ExponentiatedGradient candidates the randomized rule is used for fairness; the
  fitted calibrator is not applied to the decision rule, to preserve the fairness
  constraint.
- **Performance trade-off**: 18 candidates are compared: 4 baselines (V2 XGBoost,
  V2 EBM, Age-excluded XGBoost, Age-excluded EBM) and 14 new candidates (per model:
  reweight Age / Income / joint, EqualizedOdds Age / Income / joint, and
  fairness-constrained HPO + joint reweigh).

## 3. Candidate comparison (exploratory test, 51,070 rows)

`worstD` = max of demographic parity, equal opportunity and equalized odds differences
across Age and Income. `worstC` = max group calibration error across Age and Income.
`breaches` = count of failed fairness policy checks across Age and Income.

| Candidate | ROC-AUC | PR-AUC | F1 | Bal. acc. | Precision | Recall | Brier | Log loss | worstD | worstC | Age DP | Age EO | Income DP | Income EO | breaches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xgboost` | 0.7596 | 0.3323 | 0.3728 | 0.6751 | 0.2927 | 0.5132 | 0.0906 | 0.3106 | 0.5938 | 0.0050 | 0.4733 | 0.5938 | 0.2912 | 0.4181 | 8 |
| `ebm` | 0.7603 | 0.3243 | 0.3764 | 0.6777 | 0.2958 | 0.5173 | 0.0905 | 0.3150 | 0.5828 | 0.0078 | 0.4602 | 0.5828 | 0.2927 | 0.4191 | 8 |
| `age_excluded_xgboost` | 0.7111 | 0.2746 | 0.3218 | 0.6354 | 0.2527 | 0.4429 | 0.0949 | 0.3276 | 0.5004 | 0.0912 | 0.0083 | 0.0485 | 0.3682 | 0.5004 | 6 |
| `age_excluded_ebm` | 0.7121 | 0.2672 | 0.3226 | 0.6344 | 0.2569 | 0.4337 | 0.0948 | 0.3281 | 0.5014 | 0.0908 | 0.0085 | 0.0583 | 0.3613 | 0.5014 | 6 |
| `xgboost_reweight_age` | 0.7224 | 0.2872 | 0.3323 | 0.6431 | 0.2619 | 0.4544 | 0.0939 | 0.3237 | 0.4797 | 0.0828 | 0.0623 | 0.0488 | 0.3595 | 0.4797 | 6 |
| `xgboost_reweight_income` | 0.7488 | 0.3100 | 0.3574 | 0.6629 | 0.2810 | 0.4906 | 0.0921 | 0.3155 | 0.6602 | 0.0596 | 0.5082 | 0.6602 | 0.0436 | 0.1008 | 7 |
| `xgboost_reweight_joint` | 0.7058 | 0.2532 | 0.3141 | 0.6331 | 0.2392 | 0.4573 | 0.0956 | 0.3308 | 0.1051 | 0.0841 | 0.0586 | 0.0313 | 0.0443 | 0.1051 | 5 |
| `xgboost_equalized_odds_age` | 0.6943 | 0.2427 | 0.2876 | 0.6140 | 0.2128 | 0.4436 | 0.1538 | 1.0310 | 0.3638 | 0.2593 | 0.0494 | 0.0528 | 0.2872 | 0.3638 | 8 |
| `xgboost_equalized_odds_income` | 0.7106 | 0.2369 | 0.3362 | 0.6463 | 0.2646 | 0.4611 | 0.1627 | 2.4120 | 0.6037 | 0.2899 | 0.4741 | 0.6037 | 0.0408 | 0.0284 | 8 |
| `xgboost_equalized_odds_joint` | 0.6815 | 0.2177 | 0.2667 | 0.5939 | 0.2036 | 0.3865 | 0.1422 | 1.7164 | 0.0660 | 0.1424 | 0.0600 | 0.0527 | 0.0235 | 0.0660 | 4 |
| `xgboost_constrained_hpo_joint` | 0.6969 | 0.2428 | 0.3071 | 0.6271 | 0.2343 | 0.4453 | 0.0963 | 0.3323 | 0.1058 | 0.0892 | 0.0357 | 0.0383 | 0.0468 | 0.1058 | 5 |
| `ebm_reweight_age` | 0.7231 | 0.2883 | 0.3321 | 0.6391 | 0.2699 | 0.4316 | 0.0939 | 0.3234 | 0.4883 | 0.0831 | 0.0476 | 0.0306 | 0.3486 | 0.4883 | 6 |
| `ebm_reweight_income` | 0.7506 | 0.3157 | 0.3611 | 0.6588 | 0.2965 | 0.4615 | 0.0918 | 0.3146 | 0.6480 | 0.0587 | 0.4756 | 0.6480 | 0.0504 | 0.1096 | 7 |
| `ebm_reweight_joint` | 0.7077 | 0.2676 | 0.3177 | 0.6414 | 0.2332 | 0.4981 | 0.0953 | 0.3288 | 0.1096 | 0.0830 | 0.0600 | 0.0183 | 0.0385 | 0.1096 | 5 |
| `ebm_equalized_odds_age` | 0.6913 | 0.2343 | 0.2552 | 0.5936 | 0.1661 | 0.5505 | 0.1963 | 1.3415 | 0.2817 | 0.3592 | 0.0429 | 0.0373 | 0.2359 | 0.2817 | 8 |
| `ebm_equalized_odds_income` | 0.6948 | 0.2266 | 0.3296 | 0.6502 | 0.2443 | 0.5061 | 0.1828 | 2.3877 | 0.5867 | 0.3323 | 0.4824 | 0.5867 | 0.0434 | 0.0462 | 8 |
| `ebm_equalized_odds_joint` | 0.6754 | 0.2043 | 0.2673 | 0.5959 | 0.1989 | 0.4074 | 0.1565 | 2.0583 | 0.0478 | 0.1726 | 0.0478 | 0.0387 | 0.0131 | 0.0367 | 4 |
| `ebm_constrained_hpo_joint` | 0.7085 | 0.2685 | 0.3164 | 0.6413 | 0.2309 | 0.5024 | 0.0953 | 0.3286 | 0.0962 | 0.0831 | 0.0624 | 0.0271 | 0.0330 | 0.0962 | 4 |

Key findings with real numbers:

- Joint reweighing cut worst disparity from 0.5938 to 0.1051 for XGBoost (ROC-AUC 0.7596 -> 0.7058, -0.0538) and from 0.5828 to 0.1096 for EBM (ROC-AUC 0.7603 -> 0.7077, -0.0527).
- Fairness-constrained HPO for EBM reached worst disparity 0.0962 and ROC-AUC 0.7085 (-0.0518). Its remaining policy breaches are calibration gaps, not parity or equalized odds.
- Joint EqualizedOdds candidates cut worst disparity to 0.0660 (XGBoost) and 0.0478 (EBM) with expected-rate fairness. Their expected-probability Brier score is high (0.1422 / 0.1565) because the randomized rule is not calibrated; calibration is the main trade-off cost.
- Age-only and Income-only mitigation reduce disparities for their target attribute but can increase the other attribute. Joint mitigation is needed for both attributes at once.
- No candidate satisfies every policy threshold. In particular, calibration bias gap and max group calibration error exceed 0.05 for all mitigated candidates that reach low parity/equalized-odds disparities. Thresholds were not relaxed.
- Policy-satisfying candidates: [] (empty).

## 4. Pareto-optimal candidates

Pareto objectives: maximize ROC-AUC, minimize worst disparity, minimize worst
calibration error. Non-dominated candidates on the exploratory test comparison:

| Candidate | ROC-AUC | worstD | worstC |
|---|---:|---:|---:|
| `ebm` | 0.7603 | 0.5828 | 0.0078 |
| `xgboost` | 0.7596 | 0.5938 | 0.0050 |
| `ebm_reweight_age` | 0.7231 | 0.4883 | 0.0831 |
| `xgboost_reweight_age` | 0.7224 | 0.4797 | 0.0828 |
| `ebm_constrained_hpo_joint` | 0.7085 | 0.0962 | 0.0831 |
| `ebm_reweight_joint` | 0.7077 | 0.1096 | 0.0830 |
| `xgboost_equalized_odds_joint` | 0.6815 | 0.0660 | 0.1424 |
| `ebm_equalized_odds_joint` | 0.6754 | 0.0478 | 0.1726 |

Policy compliance detail for the main low-disparity candidates:

- `ebm_constrained_hpo_joint`: failed checks = {'Age': ['calibration_bias_gap', 'max_group_calibration_error'], 'Income': ['calibration_bias_gap', 'max_group_calibration_error']}.
- `xgboost_reweight_joint`: failed checks = {'Age': ['calibration_bias_gap', 'max_group_calibration_error'], 'Income': ['calibration_bias_gap', 'equalized_odds_difference', 'max_group_calibration_error']}.
- `ebm_reweight_joint`: failed checks = {'Age': ['calibration_bias_gap', 'max_group_calibration_error'], 'Income': ['calibration_bias_gap', 'equalized_odds_difference', 'max_group_calibration_error']}.
- `ebm_equalized_odds_joint`: failed checks = {'Age': ['calibration_bias_gap', 'max_group_calibration_error'], 'Income': ['calibration_bias_gap', 'max_group_calibration_error']}.
- `xgboost_equalized_odds_joint`: failed checks = {'Age': ['calibration_bias_gap', 'max_group_calibration_error'], 'Income': ['calibration_bias_gap', 'max_group_calibration_error']}.

No thresholds were relaxed and no candidate was promoted automatically.

## 5. Recourse fairness improvement

Changes to `src/recourse_fairness.py` and `configs/fairness_policy.json`:

- `sample_per_group` increased from 8 to 100 (up to 500 stratified predicted-default
  applicants per model, 100 per Age group where available).
- DiCE random search is supplemented by a deterministic batched local constrained
  search. It explores single-feature, pair and all-maximum changes inside the same
  realistic financial and time limits. Sensitive and restricted features never change.
- Candidate validation and robustness variants use batched model prediction calls.
- The maximum-change probe is no longer called proven absence. Failed searches are
  reported as `search_unsuccessful` (probe lowers risk) or `inconclusive_search`
  (probe does not lower risk; non-monotonic models are not proven infeasible).

Before/after summary (exploratory test split):

| Model | Sample | Availability | Avg. cost | Avail. gap | Cost gap | Robustness | Sparsity | Status counts | Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `ebm` (before) | 40 | 0.2000 | 0.1574 | 0.3750 | 0.1551 | 0.8958 | 0.7292 | {'available': 8, 'proven_absence_within_policy_bounds': 6, 'search_unsuccessful': 26} | availability_gap, average_cost_gap |
| `xgboost` (before) | 40 | 0.0500 | 0.1532 | 0.1250 | 0.0216 | 0.7500 | 0.8333 | {'available': 2, 'proven_absence_within_policy_bounds': 9, 'search_unsuccessful': 29} | availability_gap, mean_robustness |
| `ebm` (after) | 500 | 0.7200 | 0.2663 | 0.3800 | 0.2170 | 0.9113 | 0.7060 | {'available': 360, 'inconclusive_search': 89, 'search_unsuccessful': 51} | availability_gap, average_cost_gap |
| `ebm_constrained_hpo_joint` (after) | 500 | 0.6760 | 0.2302 | 0.0800 | 0.0299 | 0.8779 | 0.7416 | {'available': 338, 'inconclusive_search': 119, 'search_unsuccessful': 43} | none |
| `xgboost` (after) | 500 | 0.7060 | 0.2520 | 0.4500 | 0.1913 | 0.9207 | 0.7210 | {'available': 353, 'inconclusive_search': 88, 'search_unsuccessful': 59} | availability_gap, average_cost_gap |
| `xgboost_reweight_joint` (after) | 500 | 0.6480 | 0.2317 | 0.1500 | 0.0547 | 0.9080 | 0.7361 | {'available': 324, 'inconclusive_search': 136, 'search_unsuccessful': 40} | availability_gap |

Search source counts after the change: `ebm`: {'dice': 3, 'local_constrained_search': 357}, `ebm_constrained_hpo_joint`: {'dice': 3, 'local_constrained_search': 335}, `xgboost`: {'dice': 5, 'local_constrained_search': 348}, `xgboost_reweight_joint`: {'dice': 14, 'local_constrained_search': 310}.

The before rows are archived in `reports/mitigation/recourse_before.json`. The
updated original-model results also replace the XGBoost/EBM recourse entries in
`reports/fairness/recourse_fairness.json` and `reports/fairness/fairness_summary.json`.
Larger samples and the local search increased availability from 0.05 to 0.71
(XGBoost) and 0.20 to 0.72 (EBM), and improved XGBoost mean robustness from 0.75
to 0.92. Availability and cost gaps between Age groups remain; the mitigated EBM
constrained-HPO candidate has no recourse flags (availability gap 0.08, cost gap 0.03).

## 6. Integration artifacts

- Aggregate report: `reports/mitigation/mitigation_report.json` (visualization-ready,
  no individual applicant records, no LoanID, `automatic_promotion: false`).
- Tables: `model_comparison.json`, `model_comparison.csv`, `pareto_frontier.json`.
- Charts: `reports/mitigation/charts/performance_fairness_tradeoff.png`,
  `candidate_performance_comparison.png`, `age_income_disparity_comparison.png`,
  `recourse_improvement.png`.
- Mitigated experimental models and metadata: `models/mitigated/`. Metadata and
  joblib artifacts for the 8 compact candidates (reweight and constrained HPO) are
  committed. The 6 EqualizedOdds ensemble binaries (21-51 MB each) are large and
  gitignored; regenerate them with `python src/run_mitigation_assessment.py
  --stage train --force-retrain`. Their full results are in the reports.
- Policy: `configs/mitigation_policy.json`. Engine: `src/bias_mitigation.py`. Runner:
  `python src/run_mitigation_assessment.py --stage all` (stages: train, evaluate, recourse).
- MLflow: experiment `fairlend_v2_bias_mitigation`, SQLite store
  `reports/mitigation/mlflow.db` (gitignored). Logged =
  True; one run per candidate plus summary artifacts.
- scikit-learn compatibility: the original XGBoost pickle was saved with 1.7.2 and
  loaded with 1.9.0. A re-serialized copy `models/compat/fairlend_xgboost_sklearn190.joblib`
  removes the warning. The original artifact is unchanged (SHA-256 matches).
  `dice_engine.load_xgboost_model` prefers the compat copy and records the check.
  Max probability difference on all 51,070 test rows = 0.0; warnings before = 5, after = 0.

## 7. Limitations

- All reduced-training candidates use only data/processed/train.csv for fitting, calibration and threshold selection.
- The existing test split has informed earlier development. Test comparisons are exploratory, not a fresh independent evaluation.
- ExponentiatedGradient and fairness-constrained HPO use stratified training subsamples to control runtime; this can reduce predictive performance.
- Mitigated models are experimental candidates. They are not automatically promoted and policy thresholds are unchanged.
- Pareto optimality is defined only on the three listed objectives for the exploratory test comparison.
- ExponentiatedGradient returns expected probabilities from a randomized classifier; calibration and threshold optimization are applied after fit.

## 8. Tests

Run: `python -W ignore -m unittest discover -s tests -v`.

New tests in `tests/test_mitigation.py` cover reweighing, group labels, training-only
splits, estimator sample weights, Pareto selection, policy compliance without
threshold relaxation, local constrained recourse candidates, inconclusive search
status, artifact privacy/structure, 100-per-group recourse and compatibility copy.

