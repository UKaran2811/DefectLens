import { useEffect, useState } from "react";

async function api(path, body) {
  const json = body && !(body instanceof FormData);
  const r = await fetch("/api/v1" + path, body === undefined ? {} : {
    method: "POST", body: json ? JSON.stringify(body) : body,
    headers: json ? { "Content-Type": "application/json" } : {},
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${r.status})`);
  return data;
}

export default function App() {
  const [profiles, setProfiles] = useState([]);
  const [subset, setSubset] = useState("pcb1");
  const [file, setFile] = useState(null);
  const [item, setItem] = useState(null);
  const [boxes, setBoxes] = useState(true);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState(null);
  const [fixes, setFixes] = useState({});
  const [reviewer, setReviewer] = useState("");
  const [comment, setComment] = useState("");
  const [stats, setStats] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const run = async (fn) => {
    setBusy(true); setError("");
    try { await fn(); } catch (e) { setError(e.message); }
    setBusy(false);
  };
  const loadStats = async () => setStats(await api("/analytics/summary"));
  useEffect(() => { run(async () => { setProfiles(await api("/profiles")); await loadStats(); }); }, []);

  const inspect = () => run(async () => {
    const form = new FormData();
    form.append("file", file); form.append("pcb_subset", subset);
    setItem(null); setAnswer(null); setFixes({}); setComment("");
    const created = await api("/inspections", form);
    setItem(await api(`/inspections/${created.id}/analyze`, {}));
    await loadStats();
  });
  const base = item && `/inspections/${item.id}`;
  const labels = profiles.find((p) => p.subset_code === item?.pcb_subset)?.labels ?? [];
  const decide = (decision) => run(async () => {
    setItem(await api(base + "/review", {
      decision, reviewer, comment,
      corrected_classes: Object.entries(fixes).filter(([, v]) => v).map(([region_id, defect_class]) => ({ region_id, defect_class })),
    }));
    await loadStats();
  });

  return (
    <>
      <header>
        <h1>DefectLens</h1>
        <p>Prototype. A qualified inspector makes the final decision.</p>
      </header>
      <main>
        <section className="bar">
          <select aria-label="PCB profile" value={subset} onChange={(e) => setSubset(e.target.value)}>
            {profiles.map((p) => <option key={p.subset_code}>{p.subset_code}</option>)}
          </select>
          <input aria-label="Board image" type="file" accept="image/png,image/jpeg,image/bmp" onChange={(e) => setFile(e.target.files[0])} />
          <button disabled={!file || busy} onClick={inspect}>{busy ? "Working…" : "Inspect board"}</button>
        </section>
        {error && <p role="alert">{error}</p>}
        {!item && <p>Choose a PCB profile and a board image to start.</p>}
        {item && (
          <div className="grid">
            <figure>
              <img src={`/api/v1${base}/image?annotated=${boxes}`} alt="Uploaded board" />
              <label><input type="checkbox" checked={boxes} onChange={(e) => setBoxes(e.target.checked)} /> Show flagged regions</label>
            </figure>
            <div>
              <h2>{item.anomaly_status.replaceAll("_", " ")}</h2>
              {item.findings.map((f) => (
                <div className="finding" key={f.region_id}>
                  <strong>{f.region_id}</strong> {f.explanation}
                  <select aria-label={`Class for ${f.region_id}`} value={fixes[f.region_id] ?? ""} onChange={(e) => setFixes({ ...fixes, [f.region_id]: e.target.value })}>
                    <option value="">Assign defect class</option>
                    {labels.map((l) => <option key={l}>{l}</option>)}
                  </select>
                </div>
              ))}
              <h3>Ask about this board</h3>
              <input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="What is visible in R1?" />
              <button disabled={!question || busy} onClick={() => run(async () => setAnswer(await api(base + "/ask", { question })))}>Ask</button>
              {answer && <p>{answer.answer}{answer.uncertain && " (uncertain)"}</p>}
              <h3>Report and review</h3>
              <button disabled={busy || !!item.review} onClick={() => run(async () => { await api(base + "/report", {}); setItem(await api(base)); })}>Create report</button>
              {item.report && <p>{item.report.summary}<br />Recommendation: {item.report.recommendation.replaceAll("_", " ")}</p>}
              {item.report && !item.review && (
                <>
                  <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Your name" />
                  <textarea value={comment} onChange={(e) => setComment(e.target.value)} placeholder="Review notes" />
                  {[["accepted", "Accept board"], ["rejected", "Reject board"], ["reinspect", "Send to reinspection"]].map(([v, t]) => (
                    <button key={v} disabled={!reviewer || busy} onClick={() => decide(v)}>{t}</button>
                  ))}
                </>
              )}
              {item.review && <p>Recorded: {item.review.decision} by {item.review.reviewer}</p>}
            </div>
          </div>
        )}
        {stats && (
          <footer>
            {stats.total} inspections
            {["status", "decisions", "defects"].map((k) => (
              <div key={k}>{k}: {Object.entries(stats[k]).map(([n, v]) => `${n.replaceAll("_", " ")} ${v}`).join(", ") || "none yet"}</div>
            ))}
          </footer>
        )}
      </main>
    </>
  );
}
