import { useState } from "react";
import {
  ArrowRight,
  Scale,
  Layers3,
  ScanLine,
  UsersRound,
  ChevronRight,
  ShieldCheck,
} from "lucide-react";
import { useData, Seg, Hint, pct, models, modelName, Meter } from "./shared";
export function Home({ nav, history, system }: any) {
  const [audit, pending] = useData("fairness/assessment");
  const [group, choose] = useState("Age"),
    [metric, pick] = useState("selection_rate_favourable"),
    [scope, scopeTo] = useState("XGBoost");
  if (pending) return pending;
  const id = scope.toLowerCase(),
    m = audit.models[id],
    groups = m.fairness[group].groups;
  const high = history.filter(
    (r: any) => r.models[id] >= m.decision_threshold,
  ).length;
  const scores = Object.keys(groups).map((k) =>
    models.map((n) => audit.models[n].fairness[group].groups[k][metric]),
  );
  const gap = Math.max(...scores.flat()) - Math.min(...scores.flat());
  return (
    <>
      <div className="hero">
        <svg
          viewBox="0 0 460 250"
          preserveAspectRatio="xMidYMid slice"
          aria-hidden="true"
        >
          {Array.from({ length: 36 }, (_, i) => (
            <path
              key={i}
              d={
                "M -10 " +
                (275 - i * 4) +
                " C 175 " +
                (280 - i * 9) +
                " 190 " +
                (-90 + i * 12) +
                " 500 " +
                (25 + i * 5)
              }
              fill="none"
              stroke={i % 6 ? "#56dfcc" : "#aefff0"}
              opacity={0.18 + i / 80}
            />
          ))}
          {[
            [139, 163],
            [251, 98],
            [333, 134],
            [414, 63],
          ].map(([x, y]) => (
            <g key={x}>
              <circle cx={x} cy={y} r="11" fill="#45efce" opacity=".15" />
              <circle cx={x} cy={y} r="4" fill="#9effeb" />
            </g>
          ))}
        </svg>
        <div>
          <small>FAIRLEND &nbsp; / &nbsp; CREDIT INTELLIGENCE</small>
          <h1>Understand credit risk.</h1>
          <p>
            Compare two models, see what shapes an estimate and explore how
            different loan terms could change it.
          </p>
          <div className="actions">
            <button className="primary" onClick={() => nav(1)}>
              New assessment <ArrowRight />
            </button>
            <button className="glass" onClick={() => nav(8)}>
              <UsersRound /> Try a demo applicant
            </button>
          </div>
        </div>
      </div>
      <div className="row">
        <h2>Evaluation snapshot</h2>
        <Seg items={["XGBoost", "EBM"]} value={scope} change={scopeTo} />
      </div>
      <div className="stats">
        {[
          [
            ScanLine,
            "Prediction accuracy",
            pct(m.predictive_metrics.accuracy),
            "Correct classifications on held-out records",
            "Correct predictions ÷ all evaluated records.",
          ],
          [
            Layers3,
            "Ranking score",
            m.predictive_metrics.roc_auc.toFixed(3),
            "ROC AUC · closer to 1 is better",
            "How often a default is ranked above a non-default in a random pair.",
          ],
          [
            Scale,
            "Policy flags",
            m.fairness_flags.length,
            "Across age and income",
            "Checks outside the project’s fairness limits.",
          ],
          [
            UsersRound,
            "Records tested",
            audit.dataset.test_rows.toLocaleString("en-US"),
            "Separate from model training",
            "The same held-out records are used to compare both models.",
          ],
        ].map(([Icon, k, v, n, h]: any) => (
          <section key={k}>
            <div className="line">
              <i className="icon">
                <Icon />
              </i>
              {k}
              <Hint text={h} />
            </div>
            <strong>{v}</strong>
            <p>{n}</p>
          </section>
        ))}
      </div>
      <div className="split">
        <section>
          <div className="row">
            <h2>Group comparison</h2>
            <Seg items={["Age", "Income"]} value={group} change={choose} />
          </div>
          <select
            aria-label="Comparison measure"
            value={metric}
            onChange={(e) => pick(e.target.value)}
          >
            <option value="selection_rate_favourable">
              Share labelled lower risk
            </option>
            <option value="true_positive_rate_favourable">
              Non-defaults correctly identified
            </option>
            <option value="mean_predicted_default_probability">
              Average predicted risk
            </option>
          </select>
          <div className="legend">
            <b>● XGBoost</b> <b>● EBM</b>
          </div>
          {Object.keys(groups).map((k, i) => (
            <div className="group" key={k}>
              <span>{k}</span>
              <div>
                {scores[i].map((v: number, j: number) => (
                  <div
                    className="line"
                    key={j}
                    title={modelName(models[j]) + " " + pct(v)}
                  >
                    <Meter n={v} color={j ? "var(--blue)" : "var(--green)"} />
                    {pct(v)}
                  </div>
                ))}
              </div>
            </div>
          ))}
          <p>
            The highest and lowest displayed rates differ by{" "}
            {(gap * 100).toFixed(1)} percentage points across both models.
          </p>
          <button className="link" onClick={() => nav(3)}>
            Explore fairness <ArrowRight />
          </button>
        </section>
        <div>
          <section>
            <div className="row">
              <h2>Recent risk</h2>
              <span className="pill">{scope}</span>
            </div>
            {history.length ? (
              <>
                <strong>
                  {high} / {history.length}
                </strong>
                <Meter n={high / history.length} />
                <p>
                  Saved assessments at or above the current cutoff in this
                  browser’s latest 50 records.
                </p>
              </>
            ) : (
              <p>Score an applicant to see your saved risk breakdown here.</p>
            )}
            <button
              className="link"
              onClick={() => nav(history.length ? 6 : 8)}
            >
              {history.length ? "Open history" : "Explore demo applicants"}{" "}
              <ChevronRight />
            </button>
          </section>
          <section>
            <div className="line">
              <ShieldCheck />
              <h2>System status</h2>
            </div>
            <p>
              {system?.live_model_count} scoring models ·{" "}
              {system?.published_candidate_count} evaluated candidates
            </p>
            <p>
              Research use only. Human review required. Automatic promotion is
              blocked.
            </p>
            <button className="link" onClick={() => nav(4)}>
              Compare models <ArrowRight />
            </button>
          </section>
        </div>
      </div>
    </>
  );
}
