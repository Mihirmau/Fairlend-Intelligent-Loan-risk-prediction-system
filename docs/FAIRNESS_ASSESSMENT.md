# FairLend V2 Responsible AI and Fairness Assessment

This module adds advanced fairness assessment, algorithmic recourse fairness and
Age sensitivity analysis to FairLend V2. It reuses the trained V2 XGBoost model,
the trained V2 EBM model and the existing DiCE engine (`src/dice_engine.py`).
It never modifies the original trained models and never promotes a model.

Policy and thresholds: `configs/fairness_policy.json`.
Output schema: `docs/fairness_output_schema.json`.
Generated reports: `reports/fairness/`.

## How to run

```bash
python src/age_sensitivity.py --trials 6 --ebm-trials 2    # experimental candidates without Age
python src/run_fairness_assessment.py                      # fairness, recourse, charts, JSON
python -m unittest discover -s tests
```

## 1. Fairness metrics and definitions

Favourable outcome: **predicted non-default** (model predicted class 0).
A favourable lending decision means the applicant is not predicted to default.
True favourable outcome: observed non-default (`Default = 0`).

Fairlearn `MetricFrame` computes group rates. Disparity metrics are:

| Metric | Definition | Policy threshold |
|---|---|---|
| Demographic Parity Difference | max group selection rate - min group selection rate. Selection rate = share of applicants predicted non-default (favourable). | <= 0.10 |
| Disparate Impact Ratio | min group selection rate / max group selection rate. 1.0 is parity. | 0.80 to 1.25 |
| Equal Opportunity Difference | max group TPR - min group TPR. TPR = share predicted non-default among true non-default applicants. | <= 0.10 |
| Equalized Odds Difference | max of the TPR difference and FPR difference. FPR = share predicted non-default among true default applicants. | <= 0.10 |
| Group-wise Calibration | Per group: mean predicted default probability vs observed default rate. Reported as calibration error (`|predicted - observed|`), signed bias, calibration bias gap across groups, and maximum group calibration error. | gap <= 0.05, max error <= 0.05 |

- Groups: configurable `Age` bands and supplementary `Income` bands in the policy.
- Each group has sample size, metrics and stratified bootstrap 95% confidence intervals.
- Groups below `min_group_size` (30) get an `insufficient_data` warning and are
  excluded from disparity metrics. Single-class groups get a `single_class_group`
  warning. Missing demographic attributes get an `attribute_unavailable` warning;
  no values are fabricated.
- Threshold breaches become `flags` with severity `review`. Thresholds are governance
  limits and are not relaxed.

### Interpretation and limitations

- Metrics show disparities in decisions or errors between groups. They do not prove
  discrimination or show the cause.
- Coarse bands can hide differences inside a band. Unclassified rows are excluded from
  disparity metrics and flagged by low sample size.
- Bootstrap intervals describe sampling uncertainty on this test split only.
- Calibration uses group-level mean prediction vs observed rate, which is coarser than
  full reliability diagrams.
- Fairness on the held-out test split does not guarantee fairness on future applicants.

## 2. Algorithmic recourse fairness

Recourse uses the existing DiCE engine on a reproducible stratified sample of
predicted-default (high-risk) applicants. Each model gets its own sample by its own
predictions. `Age` group stratification and `sample_per_group` are in the policy.

Realistic constraints (apply on top of the existing counterfactual policy bounds):

| Feature | Limit | Time at limit | Cost weight |
|---|---|---:|---:|
| Income | increase <= 50% and <= 50,000 | 12 months | 0.25 |
| MonthsEmployed | increase <= 24 months | 24 months | 0.15 |
| CreditScore | increase <= 100 points | 24 months | 0.25 |
| LoanAmount | decrease <= 40% | 6 months | 0.15 |
| DTIRatio | decrease <= 0.30 | 12 months | 0.10 |
| LoanTerm | decrease <= 24 months | 0 months | 0.10 |

Total estimated time is the maximum across changed features and must be <= 24 months.
Sensitive attributes (`Age`, `MaritalStatus`) are never changed.

Normalized recourse cost:
`cost = (sum(weight_i * utilization_i) + time_weight * (estimated_months / 24)) / (sum(weight_i) + time_weight)`
where `utilization_i = change_i / realistic_limit_i`. Cost is in [0, 1].

Recourse metrics:

| Metric | Definition |
|---|---|
| Recourse Availability Rate | Share of sampled high-risk applicants with at least one model-valid scenario that meets realistic constraints. |
| Availability Gap | Max group availability rate - min group availability rate. |
| Average Recourse Cost | Mean normalized cost of the cheapest feasible scenario per applicant with recourse. |
| Cost Gap | Max group mean cost - min group mean cost. |
| Counterfactual Validity | Valid returned scenarios / all returned DiCE scenarios. Valid means only actionable features changed, sensitive features unchanged, and the model predicts non-default below the threshold. |
| Sparsity | Mean number of changed features and `1 - changed / actionable_count` for the selected scenario. |
| Robustness | Mean share of deterministic perturbations (+/-1% on changed numeric features, +/-2% on contextual `InterestRate`) that stay below the decision threshold. |

Search status distinguishes failure from absence:

- `available`: at least one feasible realistic scenario was found (DiCE or the batched
  local constrained search).
- `search_unsuccessful`: no feasible scenario was found, but the maximum favourable
  realistic change lowers risk. The search may have failed; absence is not proven.
- `inconclusive_search`: no feasible scenario was found and the maximum favourable
  realistic change did not lower risk. This is a bounds probe only. A non-monotonic
  model can still have other feasible combinations, so absence is not proven and no
  `proven_absence` status is assigned.
- `search_error`: the engine raised an error and no feasible scenario was found.

Limitation: a maximum-change bounds probe cannot establish impossibility for
non-monotonic models. Recourse cost is a transparent proxy, not a monetary estimate.
A batched local constrained search supplements DiCE within the realistic financial and
time limits. The latest recourse evaluation samples up to 100 predicted-default
applicants per Age group (see `docs/BIAS_MITIGATION.md` and
`reports/mitigation/recourse_improvement.json`). The tables in section 5.2 show the
earlier 8-per-group run.

## 3. Age sensitivity analysis

Experimental XGBoost and EBM candidates are trained without `Age`:

- Tuning: Optuna cross-validation on the fit split inside `train.csv` only.
- Threshold: F1 optimization on a validation split inside `train.csv`.
- Test split: scored once after all choices are fixed.
- Original `models/fairlend_xgboost.joblib` and `models/ebm_v2.joblib` are untouched.
- `Age` remains available only as an evaluation attribute, never as a model input.
- Per record in `train_metadata`, see `reports/fairness/age_sensitivity.json`.

## 4. Outputs and integration

- `reports/fairness/fairness_assessment.json`: full structured report for backend,
  frontend and Gemini.
- `reports/fairness/fairness_summary.json`: compact summary with flags and charts.
- `reports/fairness/recourse_fairness.json`: recourse assessment per model.
- `reports/fairness/age_sensitivity.json`: Age-excluded comparison.
- `reports/fairness/charts/`: visualization-ready PNG charts.
- No individual applicant records or datasets are written to tracked reports.

Recommendations are mitigation **experiments only** (no automatic promotion). They are
generated only when a policy threshold is breached or for monitoring when none is.

## 5. Measured V2 results (held-out test split, 51,070 rows)

Source: `reports/fairness/fairness_assessment.json`,
`reports/fairness/recourse_fairness.json`, `reports/fairness/age_sensitivity.json`.
Favourable outcome = predicted non-default. Policy thresholds: DP difference <= 0.10,
DI ratio 0.80-1.25, EO difference <= 0.10, equalized-odds difference <= 0.10,
calibration bias gap <= 0.05, max group calibration error <= 0.05.
95% intervals are stratified percentile bootstrap (300 resamples, seed 42).

### 5.1 Fairness metrics

| Model | Attribute | DP diff [95% CI] | DI ratio [95% CI] | EO diff [95% CI] | Eq. odds diff [95% CI] | Calib. bias gap | Max calib. error | Flags |
|---|---|---:|---:|---:|---:|---:|---:|---|
| V2 XGBoost | Age | 0.473 [0.462, 0.485] | 0.512 [0.499, 0.523] | 0.418 [0.406, 0.431] | 0.594 [0.561, 0.624] | 0.008 | 0.005 | 4 |
| V2 XGBoost | Income | 0.291 [0.282, 0.304] | 0.665 [0.652, 0.676] | 0.238 [0.228, 0.250] | 0.418 [0.388, 0.452] | 0.006 | 0.005 | 4 |
| V2 EBM | Age | 0.460 [0.448, 0.473] | 0.524 [0.511, 0.536] | 0.403 [0.391, 0.417] | 0.583 [0.548, 0.616] | 0.003 | 0.003 | 4 |
| V2 EBM | Income | 0.293 [0.283, 0.305] | 0.663 [0.650, 0.674] | 0.237 [0.228, 0.251] | 0.419 [0.387, 0.452] | 0.010 | 0.008 | 4 |
| Age-excluded XGBoost | Age | 0.008 [0.004, 0.020] | 0.990 [0.976, 0.995] | 0.038 [0.029, 0.050] | 0.048 [0.035, 0.099] | 0.154 | 0.091 | 2 |
| Age-excluded XGBoost | Income | 0.368 [0.358, 0.380] | 0.584 [0.572, 0.596] | 0.320 [0.308, 0.331] | 0.500 [0.477, 0.534] | 0.010 | 0.007 | 4 |
| Age-excluded EBM | Age | 0.009 [0.005, 0.019] | 0.989 [0.976, 0.994] | 0.037 [0.029, 0.048] | 0.058 [0.043, 0.105] | 0.154 | 0.091 | 2 |
| Age-excluded EBM | Income | 0.361 [0.350, 0.373] | 0.598 [0.586, 0.610] | 0.310 [0.297, 0.323] | 0.501 [0.477, 0.537] | 0.010 | 0.007 | 4 |

Selection rate (favourable = predicted non-default), V2 XGBoost / V2 EBM:

| Age group | N | XGBoost | EBM |
|---|---:|---:|---:|
| 18-25 | 7,801 | 0.496 | 0.506 |
| 26-35 | 9,896 | 0.653 | 0.656 |
| 36-45 | 9,981 | 0.825 | 0.817 |
| 46-55 | 9,779 | 0.911 | 0.916 |
| 56-69 | 13,613 | 0.969 | 0.966 |

| Income group | N | XGBoost | EBM |
|---|---:|---:|---:|
| under_40k | 9,467 | 0.578 | 0.577 |
| 40k_to_79k | 15,239 | 0.808 | 0.810 |
| 80k_to_119k | 15,089 | 0.868 | 0.869 |
| 120k_and_above | 11,275 | 0.869 | 0.868 |

Both original models breach the Age and Income parity, impact, opportunity and
equalized-odds thresholds. Group-wise calibration errors are small for both original
models (<= 0.010). No insufficient-data warnings were raised (all groups > 30 rows).

### 5.2 Recourse fairness (DiCE, stratified sample of 8 predicted-default applicants per Age group)

| Metric (threshold) | V2 XGBoost | V2 EBM |
|---|---:|---:|
| Sampled applicants | 40 | 40 |
| Available / search unsuccessful / proven absence | 2 / 29 / 9 | 8 / 26 / 6 |
| Availability rate | 0.05 | 0.20 |
| Availability gap (<= 0.10) | 0.125 (flag) | 0.375 (flag) |
| Average recourse cost | 0.153 | 0.157 |
| Cost gap (<= 0.10) | 0.022 | 0.155 (flag) |
| Counterfactual validity | 1.00 (120/120) | 1.00 (113/113) |
| Mean changed features | 1.00 | 1.63 |
| Mean sparsity score | 0.833 | 0.729 |
| Mean robustness (>= 0.80) | 0.75 (flag) | 0.90 |
| Mean estimated months | 7.4 | 6.0 |

These section 5.2 numbers are the earlier 8-per-group run. The old
`proven_absence_within_policy_bounds` label was a bounds probe only and is no longer
used. Updated results with 100 applicants per Age group, a batched local constrained
search and the `inconclusive_search` status are in
`reports/mitigation/recourse_improvement.json` and `docs/BIAS_MITIGATION.md`.

### 5.3 Age sensitivity (same held-out 51,070 rows; originals untouched)

| Metric | XGBoost orig. | XGBoost no Age | Delta | EBM orig. | EBM no Age | Delta |
|---|---:|---:|---:|---:|---:|---:|
| ROC-AUC | 0.7596 | 0.7111 | -0.0485 | 0.7603 | 0.7121 | -0.0482 |
| PR-AUC | 0.3323 | 0.2746 | -0.0576 | 0.3243 | 0.2672 | -0.0572 |
| F1 | 0.3728 | 0.3218 | -0.0510 | 0.3764 | 0.3226 | -0.0537 |
| Balanced accuracy | 0.6751 | 0.6354 | -0.0397 | 0.6777 | 0.6344 | -0.0433 |
| Age DP difference | 0.4733 | 0.0083 | -0.4650 | 0.4602 | 0.0085 | -0.4516 |
| Age DI ratio | 0.5118 | 0.9896 | +0.4779 | 0.5237 | 0.9895 | +0.4658 |
| Age EO difference | 0.4182 | 0.0380 | -0.3802 | 0.4032 | 0.0368 | -0.3664 |
| Age Eq. odds difference | 0.5938 | 0.0485 | -0.5453 | 0.5828 | 0.0583 | -0.5245 |
| Age calibration bias gap | 0.0082 | 0.1535 | +0.1454 | 0.0027 | 0.1544 | +0.1516 |

Removing Age sharply lowers Age selection and error disparities, but lowers
discrimination performance and raises the Age calibration bias gap (about 0.15).
Age information still leaks through correlated features. The Age-excluded candidates
are experimental and are not promoted.

### 5.4 Recommendations and limitations

Five experiment-only recommendations were generated (`mitigation_threshold_review`,
`mitigation_reweighting`, `mitigation_postprocessing`, `mitigation_age_feature`,
`mitigation_recourse`); each has `automatic_promotion: false`.

Limitations: binary favourable-outcome fairness only; the dataset has no race, sex,
or ethnicity attributes, so only Age and Income were assessed; bootstrap intervals
use one seed; recourse sample is small and descriptive; recourse cost is a proxy;
bounds probes are not exhaustive for non-monotone models; Age-excluded models still
carry correlated information; results are on the V2 test split only.
