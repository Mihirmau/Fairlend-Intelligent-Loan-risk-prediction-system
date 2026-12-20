const fmt = (v: number) => (v == null ? "—" : v.toFixed(4));
export function Bars({ rows }: { rows: [string, number][] }) {
  const max = Math.max(...rows.map((r) => Math.abs(r[1])), 0.001);
  return rows.map(([k, v]) => (
    <div className="bar" key={k}>
      {k}
      <div className="track">
        <div
          style={{
            width: (100 * Math.abs(v)) / max + "%",
            background: v > 0 ? "#d56556" : "#059073",
          }}
        />
      </div>
      {fmt(v)}
    </div>
  ));
}
