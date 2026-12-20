import { useState, useEffect, lazy, Suspense } from "react";
import { createRoot } from "react-dom/client";
import {
  LayoutDashboard,
  ClipboardList,
  ChartNoAxesColumn,
  Scale,
  FlaskConical,
  MessagesSquare,
  History,
  BookOpen,
  UsersRound,
  SlidersHorizontal,
  Activity,
  PanelLeft,
  Moon,
  Sun,
  ChevronRight,
  ShieldCheck,
  Send,
  ArrowRight,
  Menu,
  X,
} from "lucide-react";
import { BrandMark } from "./components/brand/BrandMark";
import { Button } from "./components/Button";
import { api } from "./api";
import { Home } from "./Home";
import { Demo, Form, Local, Scenarios, Gauges } from "./Assessment";
import { Loading, pct, Seg, models, nice } from "./shared";
import { Learning } from "./Learning";
import "./index.css";
import "./console.css";
const Answer = lazy(() => import("./Answer"));
const Reports = lazy(() => import("./Reports"));
const names = [
  "Overview",
  "Assessment",
  "EBM insights",
  "Fairness",
  "Model lab",
  "Assistant",
  "History",
  "Learning Centre",
  "Demo applicants",
  "Scenarios",
  "Results",
];
const routes = [
  "overview",
  "assessment",
  "insights",
  "fairness",
  "lab",
  "assistant",
  "history",
  "learn",
  "demo",
  "scenarios",
  "results",
];
const icons = [
  LayoutDashboard,
  ClipboardList,
  ChartNoAxesColumn,
  Scale,
  FlaskConical,
  MessagesSquare,
  History,
  BookOpen,
  UsersRound,
  SlidersHorizontal,
  Activity,
];
const titles = [
  null,
  "Loan assessment",
  "Why did the model predict this risk?",
  "Fairness & recourse",
  "Model laboratory",
  "Assistant",
  "Assessment history",
  "Learning Centre",
  "Try a Demo Applicant",
  "What changes could reduce the predicted risk?",
  "Risk assessment",
];
const tour = [
  [
    0,
    "Read the dashboard",
    "Switch models and compare age or income groups. These statistics come from the held-out evaluation.",
  ],
  [
    8,
    "Try an applicant",
    "Choose Load and analyze. Applicant B has examples within the financial limits.",
  ],
  [
    10,
    "Read both estimates",
    "Each gauge shows the chance of default. The small mark is the model’s cutoff.",
  ],
  [
    2,
    "Explore the reasons",
    "Select a factor to see which way it moves the EBM score.",
  ],
  [
    9,
    "Test a change",
    "Move a slider or apply a feasible scenario. Your original score stays saved.",
  ],
] as const;
const current = () => Math.max(0, routes.indexOf(location.hash.slice(1)));
function App() {
  const [tab, go] = useState(current),
    [dark, theme] = useState(localStorage.theme === "dark"),
    [mini, collapse] = useState(false),
    [open, drawer] = useState(false),
    [level, modeTo] = useState(localStorage.level || "Beginner"),
    [guide, step] = useState(localStorage.toured ? -1 : 0);
  const [schema, setSchema] = useState<any>(),
    [history, setHistory] = useState<any[]>([]),
    [system, sys] = useState<any>();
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
  function nav(i: number) {
    location.hash = routes[i];
    go(i);
    drawer(false);
    fail("");
    window.scrollTo(0, 0);
  }
  useEffect(() => {
    function sync() {
      go(current());
      window.scrollTo(0, 0);
    }
    function escape(e: KeyboardEvent) {
      if (e.key === "Escape") drawer(false);
    }
    window.addEventListener("hashchange", sync);
    window.addEventListener("keydown", escape);
    return () => {
      window.removeEventListener("hashchange", sync);
      window.removeEventListener("keydown", escape);
    };
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.theme = dark ? "dark" : "light";
  }, [dark]);
  useEffect(() => {
    document.title = names[tab] + " · FairLend";
  }, [tab]);
  async function run(fn: () => Promise<void>) {
    wait(true);
    fail("");
    try {
      await fn();
    } catch (e) {
      fail(String(e));
      window.scrollTo(0, 0);
    } finally {
      wait(false);
    }
  }
  async function refresh() {
    setHistory((await api("predictions")).predictions);
  }
  function init() {
    void run(async () => {
      const [s, d] = await Promise.all([
        api("schema"),
        api("status"),
        refresh(),
      ]);
      sys(d);
      setSchema(s.features);
      status(
        d.assistant.gemini_configured
          ? "Gemini configured"
          : "Local report · Gemini credentials missing",
      );
    });
  }
  useEffect(init, []);
  async function activate(r: any, persist: boolean) {
    if (persist) {
      save({ ...r, schema });
      simulate(null);
      talk([]);
      ask("");
      fill(r.applicant);
    } else simulate({ ...r, schema });
    show({});
    nav(10);
    const applicant = r.applicant;
    await Promise.all(
      ["local", ...models].map(async (id) => {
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
    if (persist) await refresh();
  }
  function score(applicant: any, persist: boolean) {
    void run(async () =>
      activate(
        await api(persist ? "predict" : "what-if", { applicant }),
        persist,
      ),
    );
  }
  function reset() {
    fill({});
    save(null);
    simulate(null);
    talk([]);
    show({});
  }
  function load(p: any, analyze: boolean) {
    reset();
    fill(p.applicant);
    if (analyze) score(p.applicant, true);
    else nav(1);
  }
  function send(message: string) {
    if (!message.trim()) return;
    nav(5);
    ask("");
    void run(async () => {
      const next = [...chat, { role: "user", content: message }];
      talk(next);
      const d = await api("assistant/chat", {
        message,
        prediction_id: saved?.prediction_id,
        level,
        history: chat
          .slice(-12)
          .map(({ role, content }) => ({ role, content })),
      });

      talk([
        ...next,
        {
          role: "assistant",
          content: d.reply,
          mode: d.mode,
          model: d.model,
          live: d.live,
        },
      ]);
    });
  }
  const empty = (
    <section>
      <h2>Start with an applicant</h2>
      <p>
        Score a new case or reopen a saved assessment to see individual results.
      </p>
      <div className="actions">
        <button onClick={() => nav(8)}>Try a demo</button>
        <button onClick={() => nav(6)}>History</button>
      </div>
    </section>
  );
  function finish() {
    localStorage.toured = "yes";
    step(-1);
  }
  return (
    <div className={(mini ? "mini " : "") + (open ? "opened " : "") + level}>
      <a
        href="#content"
        className="skip"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("content")?.focus();
        }}
      >
        Skip to content
      </a>
      {open && (
        <button
          aria-label="Close navigation"
          className="shade"
          onClick={() => drawer(false)}
        />
      )}
      <aside>
        <div className="logo">
          <BrandMark size={35} />
          <span>FairLend</span>
          <small>V2</small>
          <button
            className="mobile"
            aria-label="Close menu"
            onClick={() => drawer(false)}
          >
            <X />
          </button>
        </div>
        <nav>
          {[
            [0, 1, 8, 6],
            [10, 2, 9, 3, 4],
            [5, 7],
          ].map((arr, j) => (
            <div key={j}>
              <small>{["Workspace", "Analysis", "Resources"][j]}</small>
              {arr.map((i) => {
                const Icon = icons[i];
                return (
                  <button
                    key={i}
                    title={names[i]}
                    aria-label={names[i]}
                    aria-current={tab === i ? "page" : undefined}
                    onClick={() => nav(i)}
                  >
                    <Icon />
                    <span>{names[i]}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </nav>
        <footer>
          <ShieldCheck />
          <span>
            Research workspace
            <br />
            <small>Manual review only</small>
          </span>
        </footer>
      </aside>
      <main inert={open}>
        <header>
          <div className="line">
            <button
              className="desktop"
              aria-label="Collapse sidebar"
              onClick={() => collapse(!mini)}
            >
              <PanelLeft />
            </button>
            <button
              className="mobile"
              aria-label="Open menu"
              onClick={() => drawer(true)}
            >
              <Menu />
            </button>
            <span className="crumb">
              Workspace <ChevronRight />
            </span>
            <b>{names[tab]}</b>
          </div>
          <div className="line">
            <span className="online">{system ? "● Online" : "Connecting"}</span>
            <Seg
              items={["Beginner", "Advanced"]}
              value={level}
              change={(s) => {
                localStorage.level = s;
                modeTo(s);
              }}
            />
            <button aria-label="Switch theme" onClick={() => theme(!dark)}>
              {dark ? <Sun /> : <Moon />}
            </button>
          </div>
        </header>
        <div id="content" tabIndex={-1}>
          {guide >= 0 && (
            <div className="tour">
              <div>
                <small>Quick tour · {guide + 1} / 5</small>
                <h3>{tour[guide][1]}</h3>
                <p>{tour[guide][2]}</p>
              </div>
              <div className="actions">
                <button onClick={finish}>Skip</button>
                <button
                  className="primary"
                  disabled={busy || (guide === 1 && tab === 8 && !saved)}
                  onClick={() => {
                    if (guide === 4) return finish();
                    if (guide === 1 && !saved) {
                      nav(8);
                      return;
                    }
                    step(guide + 1);
                    nav(tour[guide + 1][0]);
                  }}
                >
                  {guide === 4
                    ? "Finish"
                    : guide === 1 && !saved
                      ? "Select a profile below"
                      : "Next"}
                </button>
              </div>
            </div>
          )}
          {error && (
            <p role="alert">
              {error} <button onClick={init}>Retry connection</button>
            </p>
          )}
          {busy && (
            <div role="status" className="progress">
              Processing…
            </div>
          )}
          {!schema ? (
            !error && <Loading />
          ) : (
            <div className="enter" key={tab + "-" + level}>
              {tab !== 0 && <h1>{titles[tab]}</h1>}
              {tab === 0 && <Home {...{ nav, history, system }} />}
              {tab === 8 && <Demo {...{ load, busy, run }} />}
              {tab === 1 && (
                <Form
                  {...{ form, fill, score, reset, nav, busy, schema, saved }}
                />
              )}
              {tab === 10 &&
                (result ? (
                  <>
                    <p>
                      {trial
                        ? "Unsaved what-if comparison"
                        : "Saved assessment · " +
                          saved.prediction_id.slice(-6)}{" "}
                      · Default means failing to repay as agreed.
                    </p>
                    <Gauges result={result} base={trial ? saved : null} />
                    <section>
                      <h2>Compare models</h2>
                      <p>
                        At or above the cutoff mark, a model labels the estimate
                        higher risk. The two estimates differ by{" "}
                        {(
                          100 *
                          Math.abs(
                            result.models.ebm.default_probability -
                              result.models.xgboost.default_probability,
                          )
                        ).toFixed(2)}{" "}
                        percentage points. Neither model decides eligibility.
                      </p>
                      <div className="actions">
                        <button className="primary" onClick={() => nav(2)}>
                          Why did I receive this prediction?
                        </button>
                        <button onClick={() => nav(9)}>
                          How could the predicted risk change?
                        </button>
                        <button onClick={() => nav(4)}>Compare Models</button>
                        <button onClick={() => nav(9)}>
                          Explore Alternative Scenarios
                        </button>
                      </div>
                      <div className="actions">
                        <button disabled={busy} onClick={() => nav(1)}>
                          Edit inputs
                        </button>
                        {trial ? (
                          <button
                            disabled={busy}
                            onClick={() => run(() => activate(saved, true))}
                          >
                            Restore original
                          </button>
                        ) : (
                          <button
                            disabled={busy}
                            onClick={() => send("Explain This Prediction")}
                          >
                            Explain This Prediction
                          </button>
                        )}
                        <button
                          disabled={busy}
                          onClick={() => {
                            reset();
                            nav(1);
                          }}
                        >
                          Reset
                        </button>
                      </div>
                      <details>
                        <summary>View all inputs</summary>
                        {Object.entries(result.applicant).map(([k, v]) => (
                          <div key={k} className="row">
                            {nice(k)}
                            <b>{String(v)}</b>
                          </div>
                        ))}
                      </details>
                    </section>
                  </>
                ) : (
                  empty
                ))}
              {tab === 2 && (result ? <Local data={analysis.local} /> : empty)}
              {tab >= 2 && tab <= 4 && (
                <Suspense fallback={<Loading />}>
                  <Reports tab={tab} />
                </Suspense>
              )}
              {tab === 9 &&
                (saved ? (
                  <>
                    {trial && (
                      <p>
                        These scenarios use your unsaved what-if inputs. Restore
                        the saved assessment on Results.
                      </p>
                    )}
                    <Scenarios saved={result} analysis={analysis} />
                    {trial && <button onClick={() => nav(10)}>Results</button>}
                  </>
                ) : (
                  empty
                ))}
              {tab === 6 && (
                <section>
                  <h2>Assessment history for this browser</h2>
                  {system.temporary_history && (
                    <p className="warn">History is temporary. Saved assessments can disappear when the free server sleeps, restarts or redeploys.</p>
                  )}
                  <p>
                    Latest 50 saved assessments. Select a row to reopen it.
                    Simulations are excluded.
                  </p>
                  {!history.length && (
                    <button onClick={() => nav(8)}>Try a demo</button>
                  )}
                  {history.map((h) => (
                    <button
                      className="record"
                      key={h.prediction_id}
                      disabled={busy}
                      onClick={() =>
                        run(async () =>
                          activate(
                            await api("predictions/" + h.prediction_id),
                            true,
                          ),
                        )
                      }
                    >
                      {new Date(h.timestamp).toLocaleString()} ·{" "}
                      {h.prediction_id.slice(-6)}
                      <b>
                        XGBoost {pct(h.models.xgboost)} · EBM{" "}
                        {pct(h.models.ebm)}
                      </b>
                      <ArrowRight />
                    </button>
                  ))}
                </section>
              )}
              {tab === 7 && (
                <Learning
                  restart={() => {
                    step(0);
                    nav(0);
                  }}
                  nav={nav}
                />
              )}
              {tab === 5 && (
                <section>
                  <div className="row">
                    <h2>FairLend assistant</h2>
                    <button
                      disabled={busy || !chat.length}
                      onClick={() => {
                        talk([]);
                        ask("");
                        status(
                          system.assistant.gemini_configured
                            ? "Gemini configured"
                            : "Local report",
                        );
                      }}
                    >
                      Clear conversation
                    </button>
                  </div>
                  <p>
                    Ask about your assessment or the evaluation reports. Keep
                    names, account numbers and personal details out of chat.
                    Recent messages and model summaries may be processed by
                    Google Gemini.
                  </p>
                  <p>
                    {mode} ·{" "}
                    {saved
                      ? "Using saved assessment " +
                        saved.prediction_id.slice(-6)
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
                      {m.role === "user" ? (
                        m.content
                      ) : (
                        <>
                          <small className={m.live ? "online" : "warn"}>
                            {m.mode} {m.model}
                          </small>
                          <Suspense fallback={<p>{m.content}</p>}>
                            <Answer text={m.content} />
                          </Suspense>
                        </>
                      )}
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
                      autoComplete="off"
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
          )}
          <p className="fine">
            Academic evaluation · No model has production approval.
          </p>
        </div>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
