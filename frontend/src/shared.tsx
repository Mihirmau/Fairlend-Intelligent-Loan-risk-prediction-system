import { useEffect, useState } from "react";
import { api } from "./api";
import { Info } from "lucide-react";
export const pct = (n: number) =>
  n == null ? "—" : (n * 100).toFixed(2) + "%";
export const fmt = (v: number) => (v == null ? "—" : v.toFixed(4));
export const nice = (s: string) =>
  s
    .replace("DTIRatio", "Debt-to-income ratio")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replaceAll("_", " ");
export function Hint({ text }: { text: string }) {
  return (
    <span className="hint" tabIndex={0} aria-label={text}>
      <Info size={14} />
      <span role="tooltip">{text}</span>
    </span>
  );
}
export function Loading() {
  return (
    <section aria-busy="true" role="status">
      <span className="sr-only">Loading</span>
      <div className="skeleton" />
      <div className="skeleton" />
      <div className="skeleton" />
    </section>
  );
}
export function useData(path: string) {
  const [data, set] = useState<any>(),
    [error, fail] = useState("");
  useEffect(() => {
    let live = true;
    api(path)
      .then((d) => live && set(d))
      .catch((e) => live && fail(String(e)));
    return () => {
      live = false;
    };
  }, [path]);
  return [
    data,
    error ? (
      <section role="alert">
        {error} <button onClick={() => location.reload()}>Retry</button>
      </section>
    ) : !data ? (
      <Loading />
    ) : null,
  ];
}
export const models = ["xgboost", "ebm"];
export const modelName = (m: string) => (m === "ebm" ? "EBM" : "XGBoost");
export function Seg({
  items,
  value,
  change,
}: {
  items: string[];
  value: string;
  change: (s: string) => void;
}) {
  return (
    <div className="seg">
      {items.map((k) => (
        <button
          type="button"
          aria-pressed={value === k}
          key={k}
          onClick={() => change(k)}
        >
          {k}
        </button>
      ))}
    </div>
  );
}
export function MathNote({ children }: { children: React.ReactNode }) {
  return (
    <details className="technical" open={localStorage.level === "Advanced"}>
      <summary>Learn more · calculation</summary>
      <p>{children}</p>
    </details>
  );
}
export function Meter({
  n,
  color = "var(--green)",
}: {
  n: number;
  color?: string;
}) {
  return (
    <div className="track">
      <div
        style={{
          width: Math.min(100, Math.abs(n) * 100) + "%",
          background: color,
        }}
      />
    </div>
  );
}
export function School() {
  const [a, A] = useState(70),
    [b, B] = useState(50);
  return (
    <section>
      <small>Illustration only · invented groups</small>
      <h2>How a selection gap works</h2>
      <p>
        Imagine two groups with 100 applicants each. Change how many receive a
        lower-risk label.
      </p>
      {[
        [a, A],
        [b, B],
      ].map(([v, set]: any, i) => (
        <label key={i}>
          Group {i ? "B" : "A"} · {v} of 100
          <input
            type="range"
            value={v}
            onChange={(e) => set(+e.target.value)}
          />
        </label>
      ))}
      <h3>Gap of {Math.abs(a - b)} percentage points</h3>
      <Meter n={Math.abs(a - b) / 100} />
      <p>Equal rates close this gap. Other differences can still exist.</p>
    </section>
  );
}
