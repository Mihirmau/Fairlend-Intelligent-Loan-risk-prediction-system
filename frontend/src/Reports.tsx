import { Explain, Group, glossary } from "./Learning";
import { Loading, School, MathNote, Meter } from "./shared";
import { useEffect, useState } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ScatterChart,
  Scatter,
  CartesianGrid,
} from "recharts";
import { api } from "./api";
import { titleCase, formatSigned } from "./lib/v2";
const fmt = (v: number) => (v == null ? "—" : v.toFixed(4));
import { Bars } from "./Bars";
function Table({ head, rows }: { head: string[]; rows: any[][] }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {head.map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
const sources = [
  [],
  [],
  ["ebm/explain/global", "ebm/explain/curves", "ebm/explain/interactions"],
  ["fairness/assessment", "fairness/age-sensitivity", "fairness/recourse"],
  ["comparison", "mitigation/pareto"],
];
export default function Reports({ tab }: { tab: number }) {
  const [cell, inspect] = useState(""),
    [filter, filterBy] = useState("all"),
    [order, sort] = useState("roc_auc"),
    [choice, chooseModel] = useState("xgboost"),
    [front, toggle] = useState(false);
  const [data, set] = useState<any[]>([]),
    [error, fail] = useState(""),
    [feature, choose] = useState("Age"),
    [model, pick] = useState("xgboost");
  useEffect(() => {
    Promise.all(sources[tab].map((path) => api(path)))
      .then(set)
      .catch((e) => fail(String(e)));
  }, [tab]);
  if (!data.length)
    return error ? (
      <section role="alert">
        {error}
        <button onClick={() => location.reload()}>Retry</button>
      </section>
    ) : (
      <Loading />
    );
  const [a, b, c] = data;
  if (tab === 2) {
    const curve = b.curves[feature];
    return (
      <>
        <section>
          <h2>Feature effects</h2>
          <p>
            EBM learns a separate shape for each input. The line shows how that
            input affects the raw score across the dataset.
          </p>
          <p>Contribution to the EBM logit across training bins</p>
          <select
            aria-label="Feature"
            value={feature}
            onChange={(e) => choose(e.target.value)}
          >
            {Object.keys(b.curves).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          <LineChart
            responsive
            width="100%"
            height={280}
            data={curve.scores.map((score: number, i: number) => ({
              score,
              bin: curve.names[i],
            }))}
          >
            <CartesianGrid vertical={false} stroke="var(--line)" />
            <XAxis dataKey="bin" minTickGap={30} />
            <YAxis width={45} />
            <Tooltip />
            <Line
              type="stepAfter"
              dataKey="score"
              stroke="var(--green)"
              strokeWidth={2}
              dot={curve.scores.length < 10}
            />
          </LineChart>
          <p>
            Higher sections push the score up. Lower sections pull it down.
            These are model associations, not predictions of what will happen if
            one input changes.
          </p>
          <MathNote>
            Each bin contributes f(x). EBM adds the selected bin values and
            interactions before applying the logistic function and calibration.
          </MathNote>
        </section>
        <section>
          <h2>Global importance</h2>
          <p>
            Longer bars mean a larger average influence, including interactions.
            They do not show whether risk rises or falls.
          </p>
          <Bars
            rows={a.feature_importance.map((r: any) => [
              r.feature,
              r.total_effect_importance,
            ])}
          />
          <p>
            {a.feature_importance[0].feature} has the largest total effect in
            this report.
          </p>
        </section>
        <section>
          <h2>Pair interactions</h2>
          <p>Rows × columns · tap or hover to inspect values</p>
          <div className="pair">
            {c.interactions.map(({ term, importance, curve: q }: any) => (
              <article key={term}>
                <h3>
                  {term} · {fmt(importance)}
                </h3>
                <div
                  className="heat"
                  style={{
                    gridTemplateColumns:
                      "repeat(" + q.scores[0].length + ",1fr)",
                  }}
                >
                  {q.scores.map((row: number[], i: number) =>
                    row.map((v, j) => (
                      <i
                        onClick={() =>
                          inspect(
                            term +
                              " · " +
                              q.left_names[i] +
                              " × " +
                              q.right_names[j] +
                              " · " +
                              fmt(v) +
                              " logit",
                          )
                        }
                        key={i + "-" + j}
                        title={
                          q.left_names[i] +
                          " × " +
                          q.right_names[j] +
                          " · " +
                          fmt(v)
                        }
                        style={{
                          background: v > 0 ? "#ce5146" : "#048a70",
                          opacity: Math.min(1, 0.08 + Math.abs(v) * 2),
                        }}
                      />
                    )),
                  )}
                </div>
                {cell.startsWith(term) && <b>{cell}</b>}
                <p>
                  Read {term.split(" & ")[0]} down the rows and{" "}
                  {term.split(" & ")[1]} across columns. Coral adds risk and
                  teal reduces it beyond the individual effects.
                </p>
              </article>
            ))}
          </div>
        </section>
      </>
    );
  }
  if (tab === 3) {
    const m = a.models[model],
      delta = b.age_excluded_minus_original[model];
    const rec = c.improvement;
    const metrics = [
      "availability_rate",
      "average_recourse_cost",
      "mean_robustness",
      "counterfactual_validity",
      "mean_sparsity_score",
      "availability_gap",
      "average_cost_gap",
    ];
    return (
      <>
        <section>
          <div className="actions">
            <h2>Group audit</h2>
            <select
              aria-label="Audit model"
              value={model}
              onChange={(e) => pick(e.target.value)}
            >
              <option value="xgboost">XGBoost</option>
              <option value="ebm">EBM</option>
            </select>
          </div>
          <p>
            {a.dataset.test_rows.toLocaleString()} held-out records · favourable
            outcome is non-default
          </p>
          {Object.entries(m.fairness).map(([name, f]: [string, any]) => (
            <article key={name}>
              <h3>
                {name} · {f.flags.length} policy breaches
              </h3>
              <Group f={f} />
              {Object.entries(f.metrics).map(([k, v]) => (
                <Explain
                  key={k}
                  k={k}
                  v={v}
                  policy={a.policy.thresholds}
                  ci={f.confidence_intervals.aggregate[k]}
                />
              ))}
              <details open={localStorage.level === "Advanced"}>
                <summary>Group data and confidence intervals</summary>
                <p>
                  Intervals show uncertainty under repeated resampling of the
                  evaluation records. Policy checks use point estimates.
                </p>
                <Table
                  head={[
                    "Metric",
                    "Estimate",
                    "95% bootstrap interval",
                    "Policy",
                  ]}
                  rows={Object.entries(f.metrics).map(
                    ([k, v]: [string, any]) => {
                      const flag = a.flags.find(
                        (r: any) =>
                          r.model === model &&
                          r.attribute === name &&
                          r.metric === k,
                      );
                      return [
                        titleCase(k),
                        fmt(v),
                        f.confidence_intervals.aggregate[k]
                          ?.map(fmt)
                          .join(" – ") || "Unavailable",
                        flag ? (
                          <b className="warn">
                            Breach ·{" "}
                            {flag.direction === "above_max" ? "max" : "min"}{" "}
                            {flag.threshold}
                          </b>
                        ) : (
                          "No flag"
                        ),
                      ];
                    },
                  )}
                />
                <Table
                  head={[
                    "Group",
                    "Count",
                    "Selection rate",
                    "Group calibration error",
                  ]}
                  rows={Object.values(f.groups).map((g: any) => [
                    g.label,
                    g.sample_size,
                    fmt(g.selection_rate_favourable),
                    fmt(g.calibration_error),
                  ])}
                />
              </details>
            </article>
          ))}
        </section>
        <section>
          <h2>Age sensitivity</h2>
          <p>
            Changes when age is excluded. Positive numbers mean the metric rose.
            Larger disparity means a wider group gap.
          </p>
          <Bars
            rows={Object.entries(delta)
              .filter(([, v]) => typeof v === "number")
              .map(([k, v]) => [titleCase(k), Number(v)])}
          />
        </section>
        <section>
          <h2>Algorithmic recourse</h2>
          <p>
            DiCE search evaluation · inconclusive searches do not prove absence
            of recourse.
          </p>
          <Table
            head={["Metric", "Before", "After"]}
            rows={metrics.map((k) => [
              titleCase(k),
              fmt(rec.before[model][k]),
              fmt(rec.after[model][k]),
            ])}
          />
          {metrics.map((k) => (
            <Explain
              key={k}
              k={k}
              v={rec.after[model][k]}
              policy={c.policy.thresholds}
            />
          ))}
          {rec.after[model].flags.map((f: any, i: number) => (
            <p className="warn" key={i}>
              {f.message}
            </p>
          ))}
        </section>
        <School />
      </>
    );
  }
  const all = a.candidates.map((r: any) => ({
    ...r,
    optimal: b.frontier.some((x: any) => x.candidate_id === r.candidate_id),
  }));
  const rows = all
    .filter(
      (r: any) =>
        (filter === "all" || filter === r.category) && (!front || r.optimal),
    )
    .sort(
      (x: any, y: any) =>
        (order === "roc_auc" ? -1 : 1) * (x[order] - y[order]),
    );
  const selected = all.find((r: any) => r.candidate_id === choice),
    baseModel = all.find((r: any) => r.candidate_id === selected.family);
  return (
    <>
      <section>
        <div className="row">
          <h2>Explore candidates</h2>
          <span className="pill">Promotion blocked</span>
        </div>
        <div className="actions">
          <select
            aria-label="Method"
            value={filter}
            onChange={(e) => filterBy(e.target.value)}
          >
            {[
              "all",
              "original",
              "reweight",
              "age_excluded",
              "equalized_odds",
              "constrained_hpo",
            ].map((k) => (
              <option value={k} key={k}>
                {titleCase(k)}
              </option>
            ))}
          </select>
          <select
            aria-label="Sort"
            value={order}
            onChange={(e) => sort(e.target.value)}
          >
            <option value="roc_auc">Best ranking first</option>
            <option value="worst_disparity">Smallest gap first</option>
            <option value="brier_score">Lowest Brier score</option>
          </select>
          <button aria-pressed={front} onClick={() => toggle(!front)}>
            Pareto only
          </button>
        </div>
        <p>
          Reweighing changes how much training records count. Exponentiated
          Gradient mixes predictors to reduce unequal error rates. Constrained
          optimization searches settings that balance performance and fairness.
          Removing age tests sensitivity to that input.
        </p>
      </section>
      <section>
        <h2>Performance and disparity</h2>
        <p>
          Horizontal axis · worst disparity (lower is better). Vertical axis ·
          ROC AUC. Teal indicates the Pareto frontier.
        </p>
        <ScatterChart
          responsive
          width="100%"
          height={310}
          margin={{ right: 24, top: 12 }}
        >
          <CartesianGrid stroke="var(--line)" />
          <XAxis
            type="number"
            dataKey="worst_disparity"
            domain={["auto", "auto"]}
            tickFormatter={fmt}
          />
          <YAxis
            type="number"
            dataKey="roc_auc"
            domain={["auto", "auto"]}
            tickFormatter={fmt}
          />
          <Tooltip
            content={({ payload }: any) =>
              payload?.length ? (
                <div className="badge">{payload[0].payload.display_name}</div>
              ) : null
            }
          />
          {[false, true].map((v) => (
            <Scatter
              key={String(v)}
              fill={v ? "var(--green)" : "var(--blue)"}
              onClick={(point: any) =>
                chooseModel(
                  point.payload?.candidate_id || point.candidate_id || choice,
                )
              }
              data={rows.filter((r: any) => r.optimal === v)}
            />
          ))}
        </ScatterChart>
        <p>
          Higher accuracy can come with larger group gaps. Look toward the upper
          left for smaller gaps and stronger ranking. Pareto candidates cannot
          improve one objective without sacrificing another, including
          calibration. Select a point or choose below.
        </p>
      </section>
      <section>
        <h2 id="comparison">Original vs selected</h2>
        <select
          aria-label="Selected model"
          value={choice}
          onChange={(e) => chooseModel(e.target.value)}
        >
          {all.map((r: any) => (
            <option key={r.candidate_id} value={r.candidate_id}>
              {r.display_name}
            </option>
          ))}
        </select>
        <p>
          {selected.category === "original"
            ? "Available for research scoring"
            : "Experimental only"}{" "}
          · {selected.policy_compliance.breach_count} policy breaches ·{" "}
          {selected.optimal ? "Pareto frontier" : "Outside frontier"}
        </p>
        {["accuracy", "roc_auc", "worst_disparity", "brier_score"].map((k) => {
          const before = baseModel.metrics[k] ?? baseModel[k],
            after = selected.metrics[k] ?? selected[k];
          return (
            <article key={k}>
              <h3>
                {titleCase(k)} · {fmt(before)} → {fmt(after)}
              </h3>
              <Meter n={before} color="var(--blue)" />
              <Meter n={after} />
              <p>{glossary[k]} Blue is the original, green the selection.</p>
            </article>
          );
        })}
        {Object.entries(selected.fairness.attributes).map(
          ([k, d]: [string, any]) => (
            <details
              key={k}
              open={d.flags.some((f: any) => f.metric.includes("calibration"))}
            >
              <summary>
                {k} policy breaches · {d.flags.length}
              </summary>
              {d.flags.map((f: any, i: number) => (
                <p key={i} className="warn">
                  {f.message}
                </p>
              ))}
            </details>
          ),
        )}
        <details open={localStorage.level === "Advanced"}>
          <summary>All performance measures</summary>
          {Object.entries(selected.metrics)
            .filter(([, v]) => typeof v === "number")
            .map(([k, v]: any) => (
              <p key={k}>
                <b>
                  {titleCase(k)} · {fmt(v)}
                </b>{" "}
                {glossary[k]}
              </p>
            ))}
        </details>
      </section>
      <section>
        <h2>{rows.length} evaluated candidates</h2>
        <p>
          Equalized Odds uses Exponentiated Gradient. Reweighing and constrained
          optimization (HPO) are experimental. Changes use the corresponding
          original model as baseline. No automatic promotion.
        </p>
        <Table
          head={[
            "Candidate",
            "Serving",
            "ROC AUC",
            "Δ AUC",
            "Worst disparity",
            "Δ disparity",
            "Breaches",
            "Pareto",
          ]}
          rows={rows.map((r: any) => {
            const base = all.find((x: any) => x.candidate_id === r.family);
            return [
              <button
                onClick={() => {
                  chooseModel(r.candidate_id);
                  document.getElementById("comparison")?.scrollIntoView();
                }}
              >
                {r.display_name}
              </button>,
              r.candidate_id === r.family ? "Live · research" : "Experimental",
              fmt(r.roc_auc),
              formatSigned(r.roc_auc - base.roc_auc, 4),
              fmt(r.worst_disparity),
              formatSigned(r.worst_disparity - base.worst_disparity, 4),
              r.policy_compliance.breach_count,
              r.optimal ? "Yes" : "—",
            ];
          })}
        />
      </section>
    </>
  );
}
