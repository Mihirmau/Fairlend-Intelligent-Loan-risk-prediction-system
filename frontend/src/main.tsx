import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  SlidersHorizontal,
  History,
  Scale,
  ChartScatter,
  MessagesSquare,
  ArrowRight,
  Send,
  ShieldCheck,
} from "lucide-react";
import { BrandMark } from "./components/brand/BrandMark";
import { Button } from "./components/Button";
import { modelColor, titleCase, formatSigned } from "./lib/v2";
import { lazy, Suspense } from "react";
import { api } from "./api";
import { Bars } from "./Bars";
const Reports = lazy(() => import("./Reports"));
import "./index.css";
import "./console.css";

const tabs = [
  "Assessment",
  "History",
  "EBM insights",
  "Fairness",
  "Mitigation",
  "Assistant",
];
const icons = [
  Activity,
  History,
  SlidersHorizontal,
  Scale,
  ChartScatter,
  MessagesSquare,
];
export const pct = (n: number) => (n * 100).toFixed(2) + "%";
const label = (s: string) =>
  s
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace("DTIRatio", "Debt-to-income ratio");
function App() {
  const [tab, go] = useState(0),
    [schema, setSchema] = useState<any>(),
    [history, setHistory] = useState<any[]>([]);
  const [saved, save] = useState<any>(),
    [trial, simulate] = useState<any>(),
    [form, fill] = useState<any>({});
  const [error, fail] = useState(""),
    [busy, wait] = useState(false),
    [chat, talk] = useState<any[]>([]);
  const [question, ask] = useState(""),
    [mode, status] = useState(""),
    [analysis, show] = useState<any>({});
  const result = trial || saved;
  function navigate(i: number) {
    go(i);
    fail("");
    window.scrollTo(0, 0);
  }
  async function run(fn: () => Promise<void>) {
    wait(true);
    fail("");
    try {
      await fn();
    } catch (e) {
      fail(String(e));
    } finally {
      wait(false);
    }
  }
  const refresh = async () =>
    setHistory((await api("predictions")).predictions);
  useEffect(() => {
    void run(async () => {
      setSchema((await api("schema")).features);
      status(
        (await api("assistant/status")).gemini_configured
          ? "Gemini configured"
          : "Local report · Gemini credentials missing",
      );
      await refresh();
    });
  }, []);
  async function activate(r: any, persist: boolean) {
    if (persist) {
      save(r);
      simulate(null);
      talk([]);
      fill(r.applicant);
      await refresh();
    } else simulate(r);
    show({});
    const applicant = r.applicant;
    await Promise.all(
      ["local", "xgboost", "ebm"].map(async (id) => {
        if (id !== "local" && !r.models[id].predicted_class) return;
        let data;
        try {
          data =
            id === "local"
              ? await api("ebm/explain/local", { applicant })
              : await api("counterfactuals", { applicant, model_id: id });
        } catch (e) {
          data = { error: String(e) };
        }
        show((old: any) => ({ ...old, [id]: data }));
      }),
    );
  }
  function send(message: string) {
    if (!message.trim()) return;
    navigate(5);
    ask("");
    void run(async () => {
      const next = [...chat, { role: "user", content: message }];
      talk(next);
      const d = await api("assistant/chat", {
        message,
        prediction_id: saved?.prediction_id,
        history: chat.slice(-10),
      });
      status(d.mode);
      talk([...next, { role: "assistant", content: d.reply }]);
    });
  }
  return (
    <>
      <aside>
        <strong>
          <BrandMark /> FairLend <small>V2</small>
        </strong>
        <nav>
          {tabs.map((tabName, i) => {
            const Icon = icons[i];
            return (
              <button
                key={i}
                aria-current={tab === i ? "page" : undefined}
                onClick={() => navigate(i)}
              >
                <Icon size={18} />
                {tabName}
              </button>
            );
          })}
        </nav>
        <footer>
          <ShieldCheck size={20} /> Research use only
          <br />
          Automatic promotion blocked
        </footer>
      </aside>
      <main>
        <header>
          <div>
            <small>CREDIT RISK &nbsp; / &nbsp; WORKSPACE</small>
            <h1>{tabs[tab]}</h1>
          </div>
          <span className="badge">Manual review only</span>
        </header>
        {error && <p role="alert">{error}</p>}
        {busy && <p role="status">Processing request…</p>}
        <div key={tab} className="enter">
          {tab === 0 && (
            <>
              {result && (
                <>
                  <div className="actions">
                    <h2>{trial ? "What-if simulation" : "Saved assessment"}</h2>
                    {trial ? (
                      <Button
                        variant="secondary"
                        disabled={busy}
                        onClick={() => run(() => activate(saved, true))}
                      >
                        Restore original
                      </Button>
                    ) : (
                      <Button
                        disabled={busy}
                        onClick={() => send("Explain This Prediction")}
                      >
                        Explain This Prediction
                      </Button>
                    )}
                  </div>
                  <div className="pair">
                    {Object.entries(result.models).map(
                      ([id, m]: [string, any]) => (
                        <section key={id}>
                          <small>
                            {id === "ebm"
                              ? "EBM · CHALLENGER"
                              : "XGBOOST · BASELINE"}
                          </small>
                          <h2 className="big">{pct(m.default_probability)}</h2>
                          <b
                            style={{
                              color: m.predicted_class ? "#ae3050" : "#04775e",
                            }}
                          >
                            {titleCase(m.risk_category)} risk
                          </b>{" "}
                          · Default probability
                          <div className="track">
                            <div
                              style={{
                                background: modelColor(id),
                                width: pct(m.default_probability),
                              }}
                            />
                            <i style={{ left: pct(m.decision_threshold) }} />
                          </div>
                          Threshold {pct(m.decision_threshold)}{" "}
                          {trial && (
                            <p>
                              Original{" "}
                              {pct(saved.models[id].default_probability)} ·{" "}
                              {formatSigned(
                                100 *
                                  (m.default_probability -
                                    saved.models[id].default_probability),
                                2,
                              )}{" "}
                              pp
                            </p>
                          )}
                        </section>
                      ),
                    )}
                  </div>
                </>
              )}
              <section>
                <h2>
                  {saved ? "Adjust applicant details" : "Applicant details"}
                </h2>
                <p>
                  {saved
                    ? "Run a what-if comparison against the saved assessment, or save a new score."
                    : "Enter the 16 model inputs to compare XGBoost and EBM. Use de-identified values."}
                </p>
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    const persist =
                      (e.nativeEvent as SubmitEvent).submitter?.getAttribute(
                        "value",
                      ) !== "trial";
                    void run(async () => {
                      const r = await api(persist ? "predict" : "what-if", {
                        applicant: form,
                      });
                      window.scrollTo(0, 0);
                      await activate(r, persist);
                    });
                  }}
                >
                  <fieldset disabled={busy}>
                    <div className="fields">
                      {Object.entries(schema || {}).map(
                        ([k, f]: [string, any]) => {
                          const props = {
                            name: k,
                            required: true,
                            value: form[k] ?? "",
                            onChange: (e: any) =>
                              fill({ ...form, [k]: e.target.value }),
                          };
                          return (
                            <label key={k}>
                              {label(k)}
                              {k === "InterestRate"
                                ? " (%)"
                                : k === "LoanTerm"
                                  ? " (months)"
                                  : ""}
                              {f.type === "numeric" ? (
                                <input
                                  {...props}
                                  type="number"
                                  min={f.training_min}
                                  max={f.training_max}
                                  step={
                                    [
                                      "Income",
                                      "LoanAmount",
                                      "InterestRate",
                                      "DTIRatio",
                                    ].includes(k)
                                      ? "any"
                                      : 1
                                  }
                                  placeholder={
                                    f.training_min + " – " + f.training_max
                                  }
                                />
                              ) : (
                                <select {...props}>
                                  <option value="">Select</option>
                                  {f.training_categories.map((v: string) => (
                                    <option key={v}>{v}</option>
                                  ))}
                                </select>
                              )}
                            </label>
                          );
                        },
                      )}
                    </div>
                    <div className="actions">
                      <Button disabled={!schema} icon={ArrowRight}>
                        Score & save
                      </Button>
                      {saved && (
                        <Button variant="secondary" value="trial">
                          Run what-if
                        </Button>
                      )}
                      <Button
                        variant="ghost"
                        type="button"
                        onClick={() => {
                          fill({});
                          save(null);
                          simulate(null);
                          talk([]);
                        }}
                      >
                        Clear
                      </Button>
                    </div>
                  </fieldset>
                </form>
              </section>
              {result && (
                <>
                  <section>
                    <h2>Local EBM explanation</h2>
                    <p>
                      Contributions to the uncalibrated logit · coral raises
                      risk, teal lowers it
                    </p>
                    {analysis.local?.terms ? (
                      <Bars
                        rows={analysis.local.terms.map((t: any) => [
                          t.term,
                          t.contribution_logit,
                        ])}
                      />
                    ) : (
                      analysis.local?.error
                    )}
                  </section>
                  <section>
                    <h2>DiCE scenarios</h2>
                    <p>
                      Hypothetical changes for the displayed scores. No outcome
                      is guaranteed.
                    </p>
                    {Object.entries(result.models).map(
                      ([id, m]: [string, any]) => (
                        <article key={id}>
                          <h3>{id.toUpperCase()}</h3>
                          {!m.predicted_class
                            ? "Already below threshold."
                            : analysis[id]?.error ||
                              analysis[id]?.message ||
                              analysis[id]?.scenarios?.map((s: any) => (
                                <div className="scenario" key={s.rank}>
                                  <b>
                                    {pct(m.default_probability)} →{" "}
                                    {pct(s.revised_probability)} · reduction{" "}
                                    {(
                                      (m.default_probability -
                                        s.revised_probability) *
                                      100
                                    ).toFixed(2)}{" "}
                                    pp
                                  </b>
                                  {s.changed_features.map((k: string) => (
                                    <p key={k}>
                                      {label(k)} · {result.applicant[k]} →{" "}
                                      {s.modified_attributes[k]}
                                    </p>
                                  ))}
                                </div>
                              ))}
                        </article>
                      ),
                    )}
                  </section>
                </>
              )}
            </>
          )}
          {tab === 1 && (
            <section>
              <h2>Saved in this browser’s workspace</h2>
              <p>Latest 50 assessments · simulations excluded</p>
              {!history.length && "No assessments saved yet."}
              {history.map((h) => (
                <button
                  className="record"
                  key={h.prediction_id}
                  disabled={busy}
                  onClick={() =>
                    run(async () => {
                      const r = await api("predictions/" + h.prediction_id);
                      navigate(0);
                      await activate(r, true);
                    })
                  }
                >
                  {new Date(h.timestamp).toLocaleString()}{" "}
                  <b>
                    XGBoost {pct(h.models.xgboost)} · EBM {pct(h.models.ebm)}
                  </b>
                  <ArrowRight size={16} />
                </button>
              ))}
            </section>
          )}
          {tab >= 2 && tab <= 4 && (
            <Suspense fallback={<p>Loading reports…</p>}>
              <Reports tab={tab} />
            </Suspense>
          )}
          {tab === 5 && (
            <section>
              <h2>FairLend assistant</h2>
              <p>
                {mode} ·{" "}
                {saved
                  ? "Using saved assessment " + saved.prediction_id.slice(-6)
                  : "Report questions only"}
                {trial ? " · Simulation excluded" : ""}
              </p>
              <div className="actions">
                {[
                  "Compare models",
                  "Explain DiCE",
                  "Age fairness",
                  "EBM effects",
                  "Mitigation",
                ].map((q) => (
                  <Button
                    key={q}
                    disabled={busy}
                    variant="secondary"
                    onClick={() => send(q)}
                  >
                    {q}
                  </Button>
                ))}
              </div>
              {chat.map((m, i) => (
                <article className={m.role} key={i}>
                  {m.content}
                </article>
              ))}
              <form
                className="actions"
                onSubmit={(e) => {
                  e.preventDefault();
                  send(question);
                }}
              >
                <input
                  aria-label="Question"
                  placeholder="Ask a follow-up"
                  maxLength={4000}
                  value={question}
                  onChange={(e) => ask(e.target.value)}
                />
                <Button icon={Send} disabled={busy || !question.trim()}>
                  Send
                </Button>
              </form>
            </section>
          )}
        </div>
        <p>Academic evaluation only · No model has production approval.</p>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
