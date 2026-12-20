import { useState } from "react";
import { School, Meter, nice, fmt } from "./shared";
export const glossary: Record<string, string> = {
  accuracy:
    "Share of all predictions classified correctly. It can mask errors when defaults are rare.",
  balanced_accuracy:
    "Average of the correct classification rates for defaults and non-defaults, giving both equal weight.",
  roc_auc:
    "Chance a default ranks above a non-default, with half credit for ties. Higher is better.",
  pr_auc:
    "Summarises how precision changes as more defaults are found. Higher is better.",
  precision: "Of records flagged as higher risk, how many actually defaulted?",
  recall: "Of actual defaults, how many were flagged?",
  f1: "Harmonic mean of precision and recall. Both must be high for a high score.",
  brier_score:
    "Average squared distance between probability and outcome. Lower is better.",
  log_loss:
    "Average penalty for incorrect probabilities. Confident mistakes cost more. Lower is better.",
  threshold: "The cutoff used to label higher risk. It is not a lending rule.",
  worst_disparity:
    "The largest measured group disparity in the comparison. Smaller is better.",
  calibration: "Agreement between predicted risk and observed default rates.",
  Pareto:
    "No other evaluated candidate improves one objective without worsening another.",
  DTI: "Monthly debt payments as a share of monthly income.",
  ML: "Machine learning finds patterns in past records to estimate an outcome for a new one.",
  XGBoost:
    "A sequence of small decision trees. Each tree helps correct the errors of earlier trees.",
  EBM: "An explainable boosting machine adds individual effects and paired interactions to a base score.",
  DiCE: "Diverse counterfactual explanations search for different input changes that cross a model cutoff.",
  fairness:
    "A review of whether groups experience similar outcomes, error rates and reliability.",
  recourse:
    "Whether realistic changes can move an estimate below a model cutoff.",
};
export const explanations: Record<string, string[]> = {
  demographic_parity_difference: [
    "Difference in lower-risk label rates. A large gap can indicate unequal access.",
    "Highest selection rate − lowest selection rate",
    "80% versus 60% gives a gap of 0.20.",
  ],
  disparate_impact_ratio: [
    "Relative access to lower-risk labels. A small ratio can reveal an imbalance even at low rates.",
    "Lowest selection rate ÷ highest selection rate",
    "60% divided by 80% gives 0.75.",
  ],
  equal_opportunity_difference: [
    "Among people who repaid, the difference in correct lower-risk labels. A gap means some reliable borrowers are more often missed.",
    "Range of P(lower risk | repaid, group)",
    "If 90 versus 80 of 100 repayers are identified, the gap is 0.10.",
  ],
  equalized_odds_difference: [
    "Checks both correct and incorrect lower-risk labels. It highlights unequal error patterns.",
    "Maximum of the true-positive and false-positive rate gaps for non-default",
    "Gaps of 0.10 and 0.15 give 0.15.",
  ],
  calibration_bias_gap: [
    "Compares overestimation and underestimation across groups. Opposite errors can hide in an overall average.",
    "Range of group mean predicted risk minus observed default rate",
    "Biases of +0.02 and −0.03 give a 0.05 gap.",
  ],
  max_group_calibration_error: [
    "Largest mismatch between estimated and observed risk in any group. This checks reliability for the worst-served group.",
    "Maximum absolute group bias",
    "A group predicted at 12% with 8% actual defaults has 0.04 error.",
  ],
  availability_rate: [
    "How often a realistic alternative was found. Low availability means fewer applicants have a practical path.",
    "Applicants with a feasible alternative ÷ sampled higher-risk applicants",
    "15 of 20 gives 0.75.",
  ],
  average_recourse_cost: [
    "Average effort for successful alternatives. Greater effort makes a change harder.",
    "Mean normalized weighted change and time cost",
    "Costs of 0.2 and 0.4 average 0.3.",
  ],
  mean_robustness: [
    "How consistently alternatives survive small input changes. A fragile result may not hold.",
    "Average share of perturbed variants remaining below cutoff",
    "9 successful variations out of 10 give 0.90.",
  ],
  counterfactual_validity: [
    "Checks that returned alternatives really cross the cutoff. Invalid suggestions can mislead.",
    "Valid returned alternatives ÷ all returned alternatives",
    "8 valid alternatives out of 10 gives 0.80.",
  ],
  mean_sparsity_score: [
    "How few inputs need changing. Fewer changes can make action simpler.",
    "Mean of 1 − changed count ÷ actionable count",
    "Changing 2 of 6 gives 0.67.",
  ],
  availability_gap: [
    "Unequal access to realistic changes across age groups can compound disadvantage.",
    "Highest minus lowest group availability",
    "80% versus 50% gives 0.30.",
  ],
  average_cost_gap: [
    "Compares typical effort across age groups. Similar access can still require unequal effort.",
    "Largest minus smallest group mean cost",
    "0.45 versus 0.20 gives 0.25.",
  ],
};
export function Explain({ k, v, policy, ci }: any) {
  const [desc, formula, example] = explanations[k] || [];
  const key = k === "mean_robustness" ? "robustness" : k,
    low = policy[key + "_min"],
    high = policy[key + "_max"];
  const breach = v < low || v > high;
  return (
    <details>
      <summary>
        {nice(k)} · {fmt(v)}{" "}
        <span className={breach ? "warn" : ""}>
          {v == null
            ? "Unavailable"
            : low == null && high == null
              ? "Descriptive"
              : breach
                ? "Outside policy"
                : "Within policy"}
        </span>
      </summary>
      <p>{desc}</p>
      <p>
        Policy ·{" "}
        {low == null && high == null
          ? "No standalone limit. Review related gaps."
          : (low != null ? "Minimum " + low + " " : "") +
            (high != null ? "Maximum " + high : "")}{" "}
        {ci && " · 95% interval " + ci.map(fmt).join(" – ")}
      </p>
      <p>Example · {example}</p>
      <details>
        <summary>How it’s calculated</summary>
        <p>{formula}</p>
      </details>
    </details>
  );
}
export function Learning({ restart, nav }: any) {
  const [q, set] = useState("");
  return (
    <>
      <section>
        <div className="row">
          <h2>Follow an assessment</h2>
          <button onClick={restart}>Restart tutorial</button>
        </div>
        <div className="actions">
          {[
            "Select a demo",
            "Review estimates",
            "See influences",
            "Test changes",
          ].map((s, i) => (
            <button key={s} onClick={() => nav([8, 10, 2, 9][i])}>
              {i + 1}. {s} →
            </button>
          ))}
        </div>
      </section>
      <section>
        <h2>How the parts fit together</h2>
        <div className="grid3">
          {[
            ["ML", "Records → patterns → estimate"],
            ["XGBoost", "Tree 1 → correction → next tree"],
            ["EBM", "Base + effects + pairs → score"],
            ["DiCE", "Original → change → rescore"],
            ["fairness", "Group A ↔ Group B → gap"],
          ].map(([k, s]) => (
            <article className="option" key={k}>
              <small>{k}</small>
              <h3>{s}</h3>
              <p>{glossary[k]}</p>
            </article>
          ))}
        </div>
      </section>
      <School />
      <section>
        <h2>Search the glossary</h2>
        <input
          type="search"
          aria-label="Search glossary"
          value={q}
          onChange={(e) => set(e.target.value)}
          placeholder="Search by term or meaning"
        />
        {Object.entries({
          ...glossary,
          ...Object.fromEntries(
            Object.entries(explanations).map(([k, v]) => [k, v.join(" · ")]),
          ),
        })
          .filter(([k, v]) =>
            (nice(k) + " " + v).toLowerCase().includes(q.toLowerCase()),
          )
          .map(([k, v]) => (
            <details key={k}>
              <summary>{nice(k)}</summary>
              <p>{v}</p>
            </details>
          ))}
        <p className="nothing">No matching terms.</p>
      </section>
    </>
  );
}
export function Group({ f }: any) {
  const [key, pick] = useState("selection_rate_favourable");
  return (
    <>
      <select
        aria-label={f.attribute + " comparison"}
        value={key}
        onChange={(e) => pick(e.target.value)}
      >
        <option value="selection_rate_favourable">Lower-risk labels</option>
        <option value="observed_default_rate">Actual default rate</option>
        <option value="mean_predicted_default_probability">
          Average estimated risk
        </option>
        <option value="calibration_error">Group calibration error</option>
      </select>
      {Object.values(f.groups).map((g: any) => (
        <div className="bar" key={g.label}>
          {g.label}
          <Meter n={g[key]} />
          {fmt(g[key])}
        </div>
      ))}
      <p>
        Longer bars indicate a higher rate. Group differences alone cannot
        establish cause.
      </p>
    </>
  );
}
