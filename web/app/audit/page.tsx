"use client";
import { useEffect, useState } from "react";
import Link from "next/link";
import { api } from "@/lib/api";
import type { AuditReport } from "@/lib/types";

const n5 = (x?: number) => (x === undefined || x === null ? "—" : x.toFixed(5));
const n3 = (x?: number) => (x === undefined || x === null ? "—" : x.toFixed(3));
const sig = (q?: number) => (q !== undefined && q <= 0.1 ? "var(--crit)" : "var(--ink-muted)");

function Bar({ v, peak }: { v: number; peak: number }) {
  const pos = v >= 0;
  const w = Math.min(100, (Math.abs(v) / peak) * 100);
  return (
    <div style={{ display: "flex", height: 9, background: "var(--surface-2)" }}>
      <div style={{ width: "50%", display: "flex", justifyContent: "flex-end" }}>
        {!pos && <div style={{ width: `${w}%`, background: "var(--ink-muted)" }} />}
      </div>
      <div style={{ width: "50%" }}>
        {pos && <div style={{ width: `${w}%`, height: "100%", background: "var(--ink)" }} />}
      </div>
    </div>
  );
}

export default function AuditPage() {
  const [a, setA] = useState<AuditReport | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);

  useEffect(() => {
    api.audit().then(setA).catch((e) => setErr(String(e)));
  }, []);

  const back = <Link href="/" className="back">← back</Link>;
  if (err) return <main>{back}<h1>Weighting audit</h1><div className="err">{err}</div></main>;
  if (!a) return <main>{back}<h1>Weighting audit</h1><div className="empty">Loading…</div></main>;
  if (!a.available)
    return (
      <main>{back}<h1>Weighting audit</h1>
        <div className="empty">
          The audit artifacts are not built. Run the scripts in docs/FEATURE_AUDIT.md.
        </div>
      </main>
    );

  const wl = a.winner.lofo ?? [];
  const ml = a.method.lofo ?? [];
  const wpeak = Math.max(...wl.map((r) => Math.abs(r.damage)), 1e-6);
  const mpeak = Math.max(...ml.map((r) => Math.abs(r.damage)), 1e-6);

  return (
    <main>
      {back}
      <h1>Is each feature weighted correctly?</h1>
      <p className="lede">
        A different question from <Link href="/features">what the model uses</Link>. That page
        asks which features the model leans on. This one asks whether it leans on them by the
        right <em>amount</em> — a feature can be the single most influential column in the
        model and still be perfectly weighted, which is exactly what <code>age_diff</code>{" "}
        turns out to be.
      </p>

      <div className="card">
        <div className="card-title">The short version</div>
        <div className="card-sub">{a.note}</div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 14,
                      marginTop: 12 }}>
          <div>
            <div style={{ fontSize: 26, fontFamily: "var(--mono)" }}>
              {a.headline.winner_survivors} / {a.headline.winner_tests}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--ink-2)" }}>
              winner-model tests surviving multiple-testing correction
            </div>
          </div>
          <div>
            <div style={{ fontSize: 26, fontFamily: "var(--mono)" }}>
              {a.headline.method_survivors} / {a.headline.method_tests}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--ink-2)" }}>
              method-model tests surviving — all on the finish axis
            </div>
          </div>
          <div>
            <div style={{ fontSize: 26, fontFamily: "var(--mono)", color: "var(--crit)" }}>
              +{n5(a.headline.method_prospective_delta)}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--ink-2)" }}>
              what the method correction does when fitted prospectively — it hurts, so it
              was not shipped
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">Winner model — most extreme tests</div>
        <div className="card-sub">
          <strong>level</strong> asks whether the loading is wrong; <strong>confidence</strong>{" "}
          whether the model is over- or under-confident where the feature is high. Sorted by
          raw p-value. The <code>q</code> column is what matters: after correcting for 2,631
          tests, none of these is below 0.10. The scan actually produces{" "}
          <em>fewer</em> small p-values than chance would.
        </div>
        <table>
          <thead>
            <tr><th>feature</th><th>test</th><th style={{ textAlign: "right" }}>coef</th>
              <th style={{ textAlign: "right" }}>p</th><th style={{ textAlign: "right" }}>q</th>
              <th style={{ textAlign: "right" }}>LOYO Δll</th></tr>
          </thead>
          <tbody>
            {(a.winner.screen ?? []).slice(0, showAll ? 99 : 8).map((r, i) => (
              <tr key={i}>
                <td style={{ fontFamily: "var(--mono)", fontSize: 11.5 }}>{r.feature}</td>
                <td style={{ color: "var(--ink-2)" }}>{r.test}</td>
                <td style={{ textAlign: "right", fontFamily: "var(--mono)" }}>{n3(r.coef)}</td>
                <td style={{ textAlign: "right", fontFamily: "var(--mono)" }}>{n3(r.p)}</td>
                <td style={{ textAlign: "right", fontFamily: "var(--mono)",
                             color: sig(r.q_value) }}>{n3(r.q_value)}</td>
                <td style={{ textAlign: "right", fontFamily: "var(--mono)" }}>{n5(r.loyo)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <div className="card-title">Method model — the finish axis</div>
        <div className="card-sub">
          KO vs submission vs decision. These <em>do</em> survive correction, and they survive
          global and per-year calibration confounds too. What they do not survive is being
          fitted prospectively — see the number above. The model has a real weakness here;
          the fix is not estimable from this much data.
        </div>
        <table>
          <thead>
            <tr><th>feature</th><th>axis</th><th style={{ textAlign: "right" }}>k(KO)</th>
              <th style={{ textAlign: "right" }}>k(SUB)</th>
              <th style={{ textAlign: "right" }}>p</th>
              <th style={{ textAlign: "right" }}>q</th></tr>
          </thead>
          <tbody>
            {(a.method.screen ?? []).slice(0, showAll ? 99 : 10).map((r, i) => (
              <tr key={i}>
                <td style={{ fontFamily: "var(--mono)", fontSize: 11.5 }}>{r.feature}</td>
                <td style={{ color: "var(--ink-2)" }}>{r.axis}</td>
                <td style={{ textAlign: "right", fontFamily: "var(--mono)" }}>{n3(r.coef_ko)}</td>
                <td style={{ textAlign: "right", fontFamily: "var(--mono)" }}>{n3(r.coef_sub)}</td>
                <td style={{ textAlign: "right", fontFamily: "var(--mono)" }}>{n3(r.p)}</td>
                <td style={{ textAlign: "right", fontFamily: "var(--mono)",
                             color: sig(r.q_value) }}>{n3(r.q_value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <div className="card-title">Leave-one-feature-out — and why it is not a to-do list</div>
        <div className="card-sub">
          Drop one feature, retrain the entire walk-forward, measure the damage. Bars right of
          centre mean the model needs the feature; bars left mean it scored better without it.
          Most features fall left — and dropping them all anyway costs{" "}
          <strong>+{n5(a.headline.prune_penalty)} log loss</strong> on years the selection
          never saw. Each is individually removable only because the others cover for it.
          Redundancy here is load-bearing.
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 22 }}>
          {[["Winner", wl, wpeak], ["Method", ml, mpeak]].map(([label, rows, peak]) => (
            <div key={label as string}>
              <div style={{ fontSize: 11.5, textTransform: "uppercase",
                            letterSpacing: ".06em", color: "var(--ink-muted)",
                            marginBottom: 8 }}>{label as string}</div>
              {(rows as typeof wl).slice(0, showAll ? 99 : 12).map((r) => (
                <div key={r.feature} style={{ display: "grid",
                      gridTemplateColumns: "150px 1fr 70px", alignItems: "center",
                      gap: 8, padding: "3px 0" }}>
                  <span style={{ fontSize: 11, fontFamily: "var(--mono)",
                                 overflow: "hidden", textOverflow: "ellipsis",
                                 whiteSpace: "nowrap" }}>{r.feature}</span>
                  <Bar v={r.damage} peak={peak as number} />
                  <span style={{ fontSize: 11, fontFamily: "var(--mono)",
                                 textAlign: "right",
                                 color: r.damage > 0 ? "var(--ink)" : "var(--ink-muted)" }}>
                    {r.damage > 0 ? "+" : ""}{r.damage.toFixed(5)}
                  </span>
                </div>
              ))}
            </div>
          ))}
        </div>
      </div>

      <button onClick={() => setShowAll(!showAll)}
              style={{ font: "inherit", fontSize: 12, padding: "6px 12px",
                       border: "1px solid var(--border-strong)",
                       background: "var(--surface)", cursor: "pointer",
                       color: "var(--ink)" }}>
        {showAll ? "show less" : "show every row"}
      </button>

      <p className="lede" style={{ marginTop: 22 }}>
        Method and full numbers: <code>FEATURE_AUDIT.md</code>,{" "}
        <code>METHOD_CORRECTION.md</code> and <code>AGE_AUDIT.md</code> in <code>docs/</code>.
      </p>
    </main>
  );
}
