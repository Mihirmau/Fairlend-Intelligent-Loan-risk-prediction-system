import { useState, useEffect } from "react";
import {
  BriefcaseBusiness,
  GraduationCap,
  Building2,
  Wallet,
  House,
  Landmark,
  UserRound,
  ArrowRight,
  Coins,
  Calendar,
  Percent,
  ChartNoAxesColumn,
} from "lucide-react";
import profiles from "./profiles.json";
import { api } from "./api";
import {
  nice,
  models,
  modelName,
  pct,
  Hint,
  MathNote,
  Meter,
  Loading,
  useData,
} from "./shared";
import { formatSigned } from "./lib/v2";
const keys = ["A", "B", "C", "D", "E", "F"];
const icons = [
  BriefcaseBusiness,
  Wallet,
  Coins,
  Building2,
  GraduationCap,
  House,
];
export function Demo({ load, busy, run }: any) {
  const [a, A] = useState(0),
    [b, B] = useState(2),
    [scores, set] = useState<any[]>([]);
  return (
    <>
      <p>
        Six synthetic applicants. Every estimate comes from the trained models.
        Select a profile to edit it or run both models immediately.
      </p>
      <div className="grid3">
        {profiles.map((p, i) => {
          const Icon = icons[i];
          return (
            <section className="demo" key={i}>
              <div className="line">
                <i className="icon">
                  <Icon />
                </i>
                <small>Applicant {keys[i]}</small>
              </div>
              <h3>{p.name}</h3>
              <p>{p.description}</p>
              <div className="row">
                <div>
                  Income<b>{p.applicant.Income.toLocaleString()}</b>
                </div>
                <div>
                  Loan<b>{p.applicant.LoanAmount.toLocaleString()}</b>
                </div>
                <div>
                  DTI<b>{pct(p.applicant.DTIRatio)}</b>
                </div>
              </div>
              <div className="actions">
                <button
                  disabled={busy}
                  className="primary"
                  onClick={() => load(p, true)}
                >
                  Load and analyze
                </button>
                <button disabled={busy} onClick={() => load(p, false)}>
                  Edit
                </button>
              </div>
            </section>
          );
        })}
      </div>
      <section>
        <h2>Compare applicants</h2>
        <div className="pair">
          {[a, b].map((v, i) => (
            <label key={i}>
              Applicant {i + 1}
              <select
                value={v}
                onChange={(e) => {
                  (i ? B : A)(+e.target.value);
                  set([]);
                }}
                disabled={busy}
              >
                {profiles.map((p, j) => (
                  <option key={j} value={j}>
                    {keys[j]} · {p.name}
                  </option>
                ))}
              </select>
            </label>
          ))}
        </div>
        <button
          disabled={busy || a === b}
          onClick={() =>
            run(async () =>
              set(
                await Promise.all(
                  [a, b].map((i) =>
                    api("what-if", { applicant: profiles[i].applicant }),
                  ),
                ),
              ),
            )
          }
        >
          Compare applicants
        </button>
        <div className="pair">
          {scores.map((r, i) => (
            <article key={i}>
              <h3>Applicant {keys[i ? b : a]}</h3>
              <Gauges result={r} />
            </article>
          ))}
        </div>
      </section>
    </>
  );
}
const groups = [
  ["Age", "Education", "MaritalStatus", "HasDependents", "HasMortgage"],
  [
    "Income",
    "EmploymentType",
    "MonthsEmployed",
    "CreditScore",
    "NumCreditLines",
    "DTIRatio",
  ],
  ["LoanAmount", "InterestRate", "LoanTerm", "LoanPurpose", "HasCoSigner"],
];
const steps = ["Personal details", "Finances", "Loan request"];
const help: Record<string, string> = {
  Age: "Age in completed years, for example 34.",
  Education: "Highest qualification completed, such as a bachelor’s degree.",
  MaritalStatus: "Current status, for example single.",
  HasDependents: "Does someone rely on this income, such as a child?",
  HasMortgage: "Is there an existing home loan?",
  Income:
    "Annual income before tax, e.g. 60,000. Use the same units as the loan.",
  EmploymentType: "Main source of work, e.g. full-time employment.",
  MonthsEmployed: "Time employed in months. Two years is 24.",
  CreditScore:
    "Credit history rating from 300 to 849. Higher scores generally indicate stronger repayment history.",
  NumCreditLines:
    "Number of active credit accounts. A card and a car loan count as two.",
  DTIRatio:
    "Monthly debt payments divided by gross monthly income. Enter 0.30 for 1,500 out of 5,000.",
  LoanAmount: "Amount requested before interest, for example 25,000.",
  InterestRate: "Annual borrowing rate in percent. Enter 8 for 8%.",
  LoanTerm: "Number of months to repay. Five years is 60 months.",
  LoanPurpose: "Main use of the money, such as a car.",
  HasCoSigner: "Will someone else also accept repayment responsibility?",
};
export function Form({
  schema,
  form,
  fill,
  score,
  reset,
  nav,
  busy,
  saved,
}: any) {
  const [step, next] = useState(0);
  if (!schema) return <Loading />;
  function invalid(k: string) {
    const f = schema[k],
      v = form[k];
    if (v == null || v === "") return "Required";
    if (f.type === "numeric") {
      if (!Number.isFinite(+v) || +v < f.training_min || +v > f.training_max)
        return "Enter " + f.training_min + " to " + f.training_max;
      if (
        !["InterestRate", "DTIRatio", "Income", "LoanAmount"].includes(k) &&
        !Number.isInteger(+v)
      )
        return "Use whole numbers";
    }
    return "";
  }
  const valid = groups[step].every((k) => !invalid(k));
  return (
    <>
      <div className="row">
        <p>Enter de-identified information only. All fields are required.</p>
        <button onClick={() => nav(8)}>
          Try a demo applicant <ArrowRight />
        </button>
      </div>
      <section>
        <small>Step {step + 1} of 3</small>
        <h2>{steps[step]}</h2>
        <Meter n={(step + 1) / 3} />
        <div className="actions">
          {steps.map((s, i) => (
            <button
              key={s}
              aria-pressed={step === i}
              disabled={
                i > step &&
                !groups
                  .slice(0, i)
                  .flat()
                  .every((k) => !invalid(k))
              }
              onClick={() => next(i)}
            >
              {i + 1}. {s}
            </button>
          ))}
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (valid) step < 2 ? next(step + 1) : score(form, true);
          }}
        >
          <fieldset disabled={busy}>
            <div className="pair">
              {groups[step].map((k) => {
                const f = schema[k],
                  Icon =
                    k.includes("Rate") || k === "DTIRatio"
                      ? Percent
                      : k.includes("Month") || k === "LoanTerm"
                        ? Calendar
                        : step === 0
                          ? UserRound
                          : step === 1
                            ? ChartNoAxesColumn
                            : Landmark;
                const props = {
                  name: k,
                  id: k,
                  value: form[k] ?? "",
                  required: true,
                  "aria-describedby": k + "-help",
                  "aria-invalid": form[k] != null && !!invalid(k),
                  onChange: (e: any) => fill({ ...form, [k]: e.target.value }),
                };
                return (
                  <div key={k}>
                    <div className="line">
                      <Icon size={16} />
                      <label htmlFor={k}>
                        {nice(k)}
                        {k === "LoanTerm"
                          ? " (months)"
                          : k === "InterestRate"
                            ? " (%)"
                            : ""}
                      </label>
                      <Hint text={help[k]} />
                    </div>
                    {f.type === "numeric" ? (
                      <input
                        {...props}
                        type="number"
                        min={f.training_min}
                        max={f.training_max}
                        step="any"
                        placeholder={f.training_min + " – " + f.training_max}
                      />
                    ) : (
                      <select {...props}>
                        <option value="">Choose one</option>
                        {f.training_categories.map((v: string) => (
                          <option key={v}>{v}</option>
                        ))}
                      </select>
                    )}
                    <p id={k + "-help"}>{help[k]}</p>
                    {form[k] != null && invalid(k) && (
                      <span className="warn">{invalid(k)}</span>
                    )}
                  </div>
                );
              })}
            </div>
            <div className="actions">
              <button disabled={!valid} className="primary">
                {step === 2 ? "Score & save" : "Continue"} <ArrowRight />
              </button>
              {step > 0 && (
                <button type="button" onClick={() => next(step - 1)}>
                  Back
                </button>
              )}
              {saved && step === 2 && (
                <button
                  type="button"
                  disabled={!valid}
                  onClick={() => score(form, false)}
                >
                  Run what-if
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  reset();
                  next(0);
                }}
              >
                Reset
              </button>
            </div>
          </fieldset>
        </form>
      </section>
    </>
  );
}
export function Gauges({ result, base }: any) {
  return (
    <div className="pair gauges">
      {models.map((id) => {
        const m = result.models[id],
          n = m.default_probability,
          t = m.decision_threshold;
        return (
          <section key={id}>
            <div className="row">
              <h3>{modelName(id)}</h3>
              <span className={m.predicted_class ? "pill warn" : "pill"}>
                {m.predicted_class ? "Higher" : "Lower"} risk
              </span>
            </div>
            <div className="gauge">
              <svg viewBox="0 0 220 120" aria-hidden="true">
                {[1, n].map((v, i) => (
                  <path
                    key={i}
                    d="M 15 110 A 95 95 0 0 1 205 110"
                    stroke={
                      i
                        ? m.predicted_class
                          ? "var(--warn)"
                          : "var(--green)"
                        : "var(--line)"
                    }
                    fill="none"
                    pathLength="100"
                    strokeDasharray={v * 100 + " 100"}
                    strokeWidth="15"
                    strokeLinecap="round"
                  />
                ))}
                <path
                  d="M 2 110 H 28"
                  stroke="var(--ink)"
                  strokeWidth="3"
                  transform={"rotate(" + 180 * t + " 110 110)"}
                />
              </svg>
              <strong>{pct(n)}</strong>
            </div>
            <p>Estimated default probability · cutoff {pct(t)}</p>
            {base && (
              <b>
                {formatSigned(
                  (n - base.models[id].default_probability) * 100,
                  2,
                )}{" "}
                percentage points from{" "}
                {pct(base.models[id].default_probability)}
              </b>
            )}
          </section>
        );
      })}
    </div>
  );
}
export function Local({ data }: any) {
  const [all, toggle] = useState(false),
    [term, select] = useState("");
  if (!data) return <Loading />;
  if (data.error) return <p role="alert">{data.error}</p>;
  const rows = [...data.terms].sort(
      (a, b) => Math.abs(b.contribution_logit) - Math.abs(a.contribution_logit),
    ),
    focus = rows.find((t) => t.term === term) || rows[0];
  return (
    <section>
      <div className="row">
        <h2>{all ? "All influences" : "Top five influences"}</h2>
        <button
          onClick={() => {
            toggle(!all);
            select("");
          }}
        >
          {all ? "Top five" : "Show all"}
        </button>
      </div>
      <p>
        EBM starts with a base score and adds a contribution for each factor.
        Select a row to read its effect.
      </p>
      {rows.slice(0, all ? rows.length : 5).map((t) => (
        <button
          className="contrib"
          key={t.term}
          aria-pressed={focus === t}
          onClick={() => select(t.term)}
        >
          {nice(t.term)}
          <Meter
            n={t.contribution_logit / Math.abs(rows[0].contribution_logit || 1)}
            color={t.contribution_logit > 0 ? "var(--warn)" : "var(--green)"}
          />
          {formatSigned(t.contribution_logit)}
        </button>
      ))}
      <p>
        {nice(focus.term)} ({focus.feature_values.join(" × ")}){" "}
        {focus.contribution_logit > 0
          ? "raises"
          : focus.contribution_logit < 0
            ? "lowers"
            : "does not change"}{" "}
        the raw score. The bars show log-odds contributions, not percentage
        points or causes.
      </p>
      <MathNote>
        Raw logit = {data.base_logit.toFixed(3)} + sum of feature and
        interaction effects. Raw probability = 1 / (1 + exp(−logit)).
        Calibration maps this to the displayed risk.
      </MathNote>
    </section>
  );
}
export function Scenarios({ saved, analysis }: any) {
  const [data, pending] = useData("fairness/recourse");
  const [values, set] = useState(saved.applicant),
    [trial, update] = useState(saved),
    [status, msg] = useState("");
  useEffect(() => {
    let live = true;
    if (values === saved.applicant) {
      update(saved);
      msg("");
      return;
    }
    msg("Updating both estimates…");
    const timer = setTimeout(
      () =>
        api("what-if", { applicant: values })
          .then((r) => {
            if (live) {
              update(r);
              msg("");
            }
          })
          .catch((e) => live && msg(String(e))),
      350,
    );
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [values, saved]);
  if (pending) return pending;
  const a = saved.applicant;
  return (
    <>
      <p>
        DiCE looks for changes that bring an estimate below its cutoff. Even
        feasible examples are hypothetical and never guarantee approval.
      </p>
      <section id="simulator">
        <div className="row">
          <h2>What-if simulator</h2>
          <button onClick={() => set(a)}>Reset to original</button>
        </div>
        <p>
          Move a slider to rescore both models within financial limits. The
          saved assessment stays unchanged.
        </p>
        <div aria-live="polite" className="live">
          {status ||
            models.map((id) => (
              <b key={id}>
                {modelName(id)} {pct(trial.models[id].default_probability)}
              </b>
            ))}
        </div>
        <div className="pair">
          {Object.entries(data.policy.constraints).map(
            ([k, c]: [string, any]) => {
              const v = a[k],
                spec = saved.schema[k],
                dec = c.type.startsWith("decrease"),
                limit =
                  c.max_increase ??
                  c.max_decrease ??
                  Math.min(
                    v * (c.max_increase_ratio ?? c.max_decrease_ratio),
                    c.max_increase_abs ?? Infinity,
                  );
              const min = dec ? Math.max(spec.training_min, v - limit) : v,
                max = dec ? v : Math.min(spec.training_max, v + limit);
              const step = ["DTIRatio", "Income", "LoanAmount"].includes(k)
                ? 0.01
                : 1;
              return (
                <label key={k}>
                  {nice(k)} · {values[k].toLocaleString()}
                  <input
                    type="range"
                    min={+min.toFixed(10)}
                    max={+max.toFixed(10)}
                    step={step}
                    value={values[k]}
                    disabled={min === max}
                    onChange={(e) =>
                      set({
                        ...values,
                        [k]: Math.max(min, Math.min(max, +e.target.value)),
                      })
                    }
                  />
                  <p>{c.description}</p>
                </label>
              );
            },
          )}
        </div>
      </section>
      {status ? (
        <section role="status">{status}</section>
      ) : (
        <Gauges result={trial} base={saved} />
      )}
      {models.map((id) => {
        const m = saved.models[id],
          d = analysis[id];
        return (
          <section key={id}>
            <h2>{modelName(id)} alternatives</h2>
            {!m.predicted_class ? (
              <p>
                The original estimate is already below the cutoff. Use the
                sliders to explore.
              </p>
            ) : !d ? (
              <Loading />
            ) : d.error ? (
              <p role="alert">{d.error}</p>
            ) : (
              <>
                {!d.scenarios.some((s: any) => s.effort.feasible) && (
                  <p className="warn">
                    The search found no option within realistic limits. This
                    does not rule out other possibilities.
                  </p>
                )}
                <div className="grid3">
                  {[...d.scenarios]
                    .sort(
                      (x, y) =>
                        Number(y.effort.feasible) - Number(x.effort.feasible),
                    )
                    .map((s) => (
                      <article className="option" key={s.rank}>
                        <small>Scenario {s.rank}</small>
                        <h3>
                          {pct(m.default_probability)} →{" "}
                          {pct(s.revised_probability)}
                        </h3>
                        <p>
                          Down {s.risk_reduction_percentage_points.toFixed(2)}{" "}
                          percentage points
                        </p>
                        {s.changes.map((x: any) => (
                          <p key={x.feature}>
                            {nice(x.feature)}
                            <br />
                            {x.from.toLocaleString()} →{" "}
                            <b>{x.to.toLocaleString()}</b>
                          </p>
                        ))}
                        {s.effort.feasible ? (
                          <>
                            <p>
                              Within limits · about{" "}
                              {Math.ceil(s.effort.estimated_months)} months ·
                              effort {s.effort.normalized_cost.toFixed(2)} / 1
                            </p>
                            <button
                              onClick={() => {
                                set({ ...a, ...s.modified_attributes });
                                document
                                  .getElementById("simulator")
                                  ?.scrollIntoView();
                              }}
                            >
                              Apply scenario
                            </button>
                          </>
                        ) : (
                          <p className="warn">
                            Outside limits ·{" "}
                            {s.effort.violations.map(nice).join(", ")}
                          </p>
                        )}
                      </article>
                    ))}
                </div>
              </>
            )}
          </section>
        );
      })}
    </>
  );
}
