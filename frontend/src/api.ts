const key = (localStorage.fairlendKey ||= crypto.randomUUID());
export async function api(path: string, body?: unknown) {
  const r = await fetch(
    (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "") +
      "/v2/" +
      path,
    {
      headers: { "Content-Type": "application/json", "X-Workspace": key },
      method: body ? "POST" : "GET",
      body: JSON.stringify(body),
    },
  );
  const data = await r.json();
  if (!r.ok)
    throw Error(
      Array.isArray(data.detail)
        ? data.detail.map((x: any) => x.loc.at(-1) + " " + x.msg).join(", ")
        : data.detail || "Request failed",
    );
  return data;
}
