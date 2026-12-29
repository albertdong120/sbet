"use client";
import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { api } from "@/lib/api";
import type { Importance } from "@/lib/types";

export default function FeaturesPage() {
  const [imp, setImp] = useState<Importance | null>(null);
  const [group, setGroup] = useState("");
  const [onlyUsed, setOnlyUsed] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.importance().then(setImp).catch((e) => setErr(String(e)));
  }, []);

  const groups = useMemo(
    () => Array.from(new Set(imp?.permutation.map((f) => f.group) ?? [])), [imp]);

  const back = <Link href="/" className="back">← back</Link>;
  if (err) return <main>{back}<h1>Features</h1><div className="err">{err}</div></main>;
  if (!imp) return <main>{back}<h1>Features</h1><div className="empty">Loading…</div></main>;

  const rows = imp.permutation.filter(
    (f) => (!group || f.group === group) && (!onlyUsed || f.in_model));
  const peak = Math.max(...imp.permutation.map((f) => Math.abs(f.delta_logloss)), 1e-6);
  const gpeak = Math.max(...imp.groups.map((g) => g.damage), 1e-6);
  const used = imp.permutation.filter((f) => f.in_model).length;

  return (
    <main>
      <Link href="/" className="back">← back</Link>
      <h1>What the model actually uses</h1>
      <p className="lede">
        Not a hand-written weight table — with gradient boosting the weights are learned, so
        the honest question is <em>which features earn their place</em>. Two independent
        measurements below, because either one alone can mislead.
      </p>

      <div className="card">
        <div className="card-title">Group ablation</div>
        <div className="card-sub">
          Delete an entire family of features, retrain from scratch, and see how much worse
          the model gets. This is the better measure of what a group is worth, because
          correlated features cover for each other under permutation.
        </div>
        {imp.groups.filter((g) => g.group !== "(nothing)").map((g) => (
          <div key={g.group} style={{ display: "grid",
                gridTemplateColumns: "120px 1fr 88px", alignItems: "center",
                gap: 12, padding: "5px 0" }}>
            <span style={{ fontSize: 12.5, textTransform: "capitalize" }}>{g.group}</span>
            <div style={{ height: 10, background: "var(--surface-2)" }}>
              <div style={{ width: `${Math.max(0, (g.damage / gpeak) * 100)}%`, height: "100%",
                            background: "var(--ink)" }} />
            </div>
            <span className="mono muted" style={{ fontSize: 11, textAlign: "right" }}>
              +{g.damage.toFixed(5)}
            </span>
          </div>
        ))}
        <div className="muted" style={{ fontSize: 11.5, marginTop: 10 }}>
          Bars are the log-loss penalty for removing that group. Longer = more essential.
        </div>
      </div>

      <div className="card">
        <div className="card-title">Permutation importance</div>
        <div className="card-sub">
          Shuffle one column and see how much log loss degrades. Measures what the trained
          model actually leans on. Anything at or below zero is noise the model is better off
          without — which is why only {used} of {imp.permutation.length} candidate features
          survived selection.
        </div>

        <div style={{ display: "flex", gap: 10, marginBottom: 14, flexWrap: "wrap" }}>
          <select value={group} onChange={(e) => setGroup(e.target.value)} style={{ width: 190 }}>
            <option value="">All groups</option>
            {groups.map((g) => <option key={g} value={g}>{g}</option>)}
          </select>
          <label className="check">
            <input type="checkbox" checked={onlyUsed}
                   onChange={(e) => setOnlyUsed(e.target.checked)} />
            <span>Only features in the model</span>
          </label>
          <span className="muted" style={{ alignSelf: "center", fontSize: 12 }}>
            {rows.length} shown
          </span>
        </div>

        <table>
          <thead>
            <tr>
              <th>Feature</th><th>Group</th>
              <th style={{ width: "34%" }}>Δ log loss when shuffled</th>
              <th style={{ textAlign: "right" }}>Value</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((f) => (
              <tr key={f.key}>
                <td>
                  <div style={{ fontWeight: 600 }}>{f.label}</div>
                  <div className="mono muted">{f.key}</div>
                </td>
                <td className="muted">{f.group}</td>
                <td>
                  <div style={{ height: 9, background: "var(--surface-2)" }}>
                    <div style={{
                      width: `${(Math.abs(f.delta_logloss) / peak) * 100}%`,
                      height: "100%",
                      background: f.delta_logloss > 0 ? "var(--ink)" : "var(--ink-muted)",
                    }} />
                  </div>
                </td>
                <td className="num mono">{f.delta_logloss.toFixed(5)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </main>
  );
}
