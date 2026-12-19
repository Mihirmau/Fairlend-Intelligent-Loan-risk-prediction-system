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
  const [data, set] = useState<any[]>([]),
    [error, fail] = useState(""),
    [feature, choose] = useState("Age"),
    [model, pick] = useState("xgboost");
  useEffect(() => {
    Promise.all(sources[tab].map((path) => api(path)))
      .then(set)
      .catch((e) => fail(String(e)));
  }, [tab]);
  if (!data.length) return <section>{error || "Loading assessment…"}</section>;
  const [a, b, c] = data;
  if (tab === 2) {
    const curve = b.curves[feature];
    return (
      <>
        <section>
          <h2>Feature effects</h2>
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
            <CartesianGrid vertical={false} stroke="#e3e9ef" />
            <XAxis dataKey="bin" minTickGap={30} />
            <YAxis width={45} />
            <Tooltip />
            <Line
              type="stepAfter"
              dataKey="score"
              stroke="#058269"
              strokeWidth={2}
              dot={curve.scores.length < 10}
            />
          </LineChart>
        </section>
        <section>
          <h2>Global importance</h2>
          <p>Total effect including interactions</p>
          <Bars
            rows={a.feature_importance.map((r: any) => [
              r.feature,
              r.total_effect_importance,
            ])}
          />
        </section>
        <section>
          <h2>Pair interactions</h2>
          <p>Rows × columns · hover for bin values and logit effect</p>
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
              <Table
                head={[
                  "Metric",
                  "Estimate",
                  "95% bootstrap interval",
                  "Policy",
                ]}
                rows={Object.entries(f.metrics).map(([k, v]: [string, any]) => {
                  const flag = a.flags.find(
                    (r: any) =>
                      r.model === model &&
                      r.attribute === name &&
                      r.metric === k,
                  );
                  return [
                    titleCase(k),
                    fmt(v),
                    f.confidence_intervals.aggregate[k]?.map(fmt).join(" – ") ||
                      "Unavailable",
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
                })}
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
            </article>
          ))}
        </section>
        <section>
          <h2>Age sensitivity</h2>
          <p>Difference after excluding age relative to the original model</p>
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
          {rec.after[model].flags.map((f: any, i: number) => (
            <p className="warn" key={i}>
              {f.message}
            </p>
          ))}
        </section>
      </>
    );
  }
  const rows = a.candidates.map((r: any) => ({
    ...r,
    optimal: b.frontier.some((x: any) => x.candidate_id === r.candidate_id),
  }));
  return (
    <>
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
          <CartesianGrid stroke="#e3e9ef" />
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
              fill={v ? "#04866d" : "#7995be"}
              data={rows.filter((r: any) => r.optimal === v)}
            />
          ))}
        </ScatterChart>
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
            const base = rows.find((x: any) => x.candidate_id === r.family);
            return [
              r.display_name,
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
