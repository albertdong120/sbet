"use client";
import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { api, type BoutContext } from "@/lib/api";
import type { Fighter, Prediction, Reliability, ModelInfo } from "@/lib/types";
import ProbBar from "@/components/ProbBar";
import ShapPlot from "@/components/ShapPlot";
import MethodPanel from "@/components/MethodPanel";
import DurationPanel from "@/components/DurationPanel";
import ReliabilityCurve from "@/components/ReliabilityCurve";
import StatCompare from "@/components/StatCompare";

export default function UfcPage() {
  const [fighters, setFighters] = useState<Fighter[]>([]);
  const [divisions, setDivisions] = useState<Record<string, string>>({});
  const [dataThrough, setDataThrough] = useState<string>("");
  const [rosterDiv, setRosterDiv] = useState<string>("");   // filters the pickers
  const [boutDiv, setBoutDiv] = useState<string>("");       // the weight the fight happens AT
  const [womens, setWomens] = useState(false);
  const [aId, setAId] = useState("");
  const [bId, setBId] = useState("");
  const [rounds, setRounds] = useState(3);
  const [title, setTitle] = useState(false);
  const [altitude, setAltitude] = useState(0);
  const [catchweight, setCatchweight] = useState(false);
  const [pred, setPred] = useState<Prediction | null>(null);
  const [rel, setRel] = useState<Reliability | null>(null);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.fighters().then((d) => {
      setFighters(d.fighters);
      setDivisions(d.divisions);
      setDataThrough(d.data_through);
      const seed = d.fighters.filter((f) => Number(f.state.n_fights ?? 0) >= 8);
      if (seed.length >= 2) { setAId(seed[0].id); setBId(seed[1].id); }
    }).catch((e) => setErr(String(e)));
    api.reliability().then(setRel).catch(() => {});
    api.modelInfo().then(setInfo).catch(() => {});
  }, []);

  // Men's and women's divisions share a weight ordinal (both flyweight is
  // 125 lb), so the roster has to be split on the explicit flag too.
  const pool = useMemo(() => {
    let rows = fighters.filter((f) => !!f.is_womens === womens);
    if (rosterDiv) rows = rows.filter((f) => String(f.div_ordinal) === rosterDiv);
    return rows;
  }, [fighters, rosterDiv, womens]);

  const A0 = fighters.find((f) => f.id === aId);
  const B0 = fighters.find((f) => f.id === bId);
  // Default the bout to the heavier man's home division, which is what the UFC
  // does in practice when two fighters from different weight classes meet.
  const effectiveDiv = boutDiv
    ? Number(boutDiv)
    : Math.max(A0?.div_ordinal ?? 0, B0?.div_ordinal ?? 0) || null;

  useEffect(() => {
    if (!pool.length) return;
    if (!pool.find((f) => f.id === aId)) setAId(pool[0].id);
    if (!pool.find((f) => f.id === bId)) setBId(pool[Math.min(1, pool.length - 1)].id);
  }, [pool]);   // eslint-disable-line react-hooks/exhaustive-deps

  async function run() {
    if (!aId || !bId || aId === bId) return;
    setBusy(true); setErr(null);
    const ctx: BoutContext = {
      div_ordinal: effectiveDiv,
      sched_rounds: rounds, is_title: title, altitude_m: altitude,
      is_catchweight: catchweight,
    };
    try { setPred(await api.predict(aId, bId, ctx)); }
    catch (e) { setErr(String(e)); }
    finally { setBusy(false); }
  }

  const A = fighters.find((f) => f.id === aId);
  const B = fighters.find((f) => f.id === bId);
  const divEntries = Object.entries(divisions).sort((x, y) => Number(x[0]) - Number(y[0]));

  return (
    <main>
      <Link href="/" className="back">← back</Link>
      <h1>UFC</h1>
      <p className="lede">
        Trained on every UFC bout since 2010 — real fighter statistics from ufcstats,
        {dataThrough && <> current through <strong>{dataThrough}</strong></>}. No betting
        odds are used as inputs, so the probability below is an independent opinion, not
        a rephrasing of the market&apos;s.
      </p>

      {err && <div className="err" style={{ marginBottom: 18 }}>{err}</div>}

      <div className="card">
        <div className="ctx-row">
          <label>
            <span>Show fighters from</span>
            <select value={rosterDiv} onChange={(e) => setRosterDiv(e.target.value)}>
              <option value="">All divisions</option>
              {divEntries.map(([ord, name]) => (
                <option key={ord} value={ord}>{name}</option>
              ))}
            </select>
          </label>
          <label>
            <span>Fight takes place at</span>
            <select value={boutDiv} onChange={(e) => setBoutDiv(e.target.value)}>
              <option value="">Auto</option>
              {divEntries.map(([ord, name]) => (
                <option key={ord} value={ord}>{name}</option>
              ))}
            </select>
          </label>
          <label>
            <span>Rounds</span>
            <select value={rounds} onChange={(e) => setRounds(Number(e.target.value))}>
              <option value={3}>3 rounds</option>
              <option value={5}>5 rounds</option>
            </select>
          </label>
          <label>
            <span>Altitude</span>
            <select value={altitude} onChange={(e) => setAltitude(Number(e.target.value))}>
              <option value={0}>Sea level</option>
              <option value={1288}>Salt Lake City (1288 m)</option>
              <option value={1609}>Denver (1609 m)</option>
              <option value={2240}>Mexico City (2240 m)</option>
            </select>
          </label>
          {/* kept together so they wrap as one block, not one checkbox at a time */}
          <div className="check-group">
            <label className="check">
              <input type="checkbox" checked={title} onChange={(e) => setTitle(e.target.checked)} />
              <span>Title fight</span>
            </label>
            <label className="check">
              <input type="checkbox" checked={catchweight}
                     onChange={(e) => setCatchweight(e.target.checked)} />
              <span>Catchweight</span>
            </label>
            <label className="check">
              <input type="checkbox" checked={womens}
                     onChange={(e) => setWomens(e.target.checked)} />
              <span>Women&apos;s divisions</span>
            </label>
          </div>
        </div>

        <div className="matchup">
          <div>
            <div className="corner-label">
              <i className="swatch" style={{ background: "var(--corner-a)" }} />red corner
            </div>
            <select value={aId} onChange={(e) => setAId(e.target.value)}>
              {pool.map((f) => <option key={f.id} value={f.id}>{f.name} · {f.record}</option>)}
            </select>
            {A && <FighterMeta f={A} />}
          </div>
          <div className="vs">VS</div>
          <div>
            <div className="corner-label">
              <i className="swatch" style={{ background: "var(--corner-b)" }} />blue corner
            </div>
            <select value={bId} onChange={(e) => setBId(e.target.value)}>
              {pool.map((f) => <option key={f.id} value={f.id}>{f.name} · {f.record}</option>)}
            </select>
            {B && <FighterMeta f={B} />}
          </div>
        </div>

        <div className="btn-row">
          <button className="btn" onClick={run} disabled={busy || !aId || !bId || aId === bId}>
            {busy ? "Running…" : "Run analysis"}
          </button>
          <button className="btn btn-ghost" onClick={() => { setAId(bId); setBId(aId); }}>
            Swap corners
          </button>
          <span className="muted" style={{ fontSize: 11.5 }}>
            Swapping gives exactly the mirrored probability — the model is symmetric by
            construction. Changing the weight class moves the number a lot: fighting away
            from your home division is one of the strongest signals in the model.
          </span>
        </div>
      </div>

      {pred && (
        <>
          <div className="card">
            <ProbBar nameA={pred.a.name} nameB={pred.b.name} pA={pred.result.prob_a} />
          </div>

          {/* Guarded: the API omits `method` if the six-class artifacts are not
              deployed, and this degrades to nothing rather than crashing. */}
          {pred.result.scope && pred.result.scope.status !== "in_range" && (
            <div className="card" style={{ borderLeft: "3px solid var(--crit)" }}>
              <div className="card-title">
                {pred.result.scope.status === "extrapolated"
                  ? "Outside the model's evidence"
                  : "Thin evidence for this matchup"}
              </div>
              <div className="card-sub">{pred.result.scope.confidence_note}</div>
              <ul style={{ margin: "10px 0 0", paddingLeft: 18, fontSize: 13,
                           color: "var(--ink-2)", lineHeight: 1.6 }}>
                {pred.result.scope.reasons.map((r) => <li key={r}>{r}</li>)}
              </ul>
            </div>
          )}

          {pred.result.method && (
            <div className="card">
              <div className="card-title">How it ends</div>
              <div className="card-sub">
                A six-class model over the same features. This is the panel the round
                count moves — over five rounds the decision rate falls from 49% to 40%
                and knockouts rise from 32% to 43%, measured across 8,430 fights. The
                win probability above deliberately stays put: distance changes how a
                fight ends, not who wins it.
              </div>
              <MethodPanel method={pred.result.method} nameA={pred.a.name}
                           nameB={pred.b.name} rounds={rounds} />
            </div>
          )}

          <div className="card">
            <div className="card-title">Why — SHAP contributions</div>
            <div className="card-sub">
              Each bar is one feature&apos;s push on the log-odds for this specific matchup,
              computed with TreeExplainer over the boosted trees plus the exact linear
              contribution from the logistic half. They sum to {pred.result.logit.toFixed(3)}.
            </div>
            <ShapPlot contributions={pred.result.features}
                      nameA={pred.a.name} nameB={pred.b.name} />
          </div>

          {pred.result.duration && (
            <div className="card">
              <div className="card-title">How long it lasts</div>
              <div className="card-sub">
                Four heads over the same features: a round distribution and three
                round-total cuts. Round totals settle at the midpoint of the next
                round, so &ldquo;over 2.5&rdquo; means the fight passes 12:30, not the
                end of round&nbsp;2. Measured walk-forward the model reads a fight
                better than the prop market does (calibration error 0.018 against
                0.056) but prices it less sharply, and has no measured edge over it —
                fair odds carry no margin, so a real line will always look worse.
              </div>
              <DurationPanel duration={pred.result.duration} />
            </div>
          )}

          <div className="card">
            <div className="card-title">Head to head</div>
            <div className="card-sub">
              Real career statistics as of {dataThrough}, computed from the fight log —
              not career averages lifted from a dataset. Highlighted side is more favourable.
            </div>
            <StatCompare a={pred.a} b={pred.b} />
          </div>
        </>
      )}

      {rel && (
        <div className="card">
          <div className="card-title">Reliability curve</div>
          <div className="card-sub">
            When the model says 70%, does that fighter win about 70% of the time? From a
            walk-forward backtest — retrained every January, scored on the fights that
            followed.
          </div>
          <div className="grid-2">
            <ReliabilityCurve data={rel} />
            <div style={{ fontSize: 12.5, color: "var(--ink-2)", lineHeight: 1.65 }}>
              <p style={{ marginTop: 0 }}>
                <strong style={{ color: "var(--ink)" }}>Above the line</strong> — too cautious.
                Underdogs it liked won more often than it said.
              </p>
              <p>
                <strong style={{ color: "var(--ink)" }}>Below the line</strong> — over-confident.
                The expensive direction: you bet as if you had a 78% edge when you had 65%.
              </p>
              <p>
                <strong style={{ color: "var(--ink)" }}>The vertical bars</strong> are 95%
                confidence intervals. If the diagonal passes through the bar, that bucket is
                calibrated as far as this much data can tell.
              </p>
              <p style={{ marginBottom: 0 }}>
                {info && <>Overall calibration error is <strong style={{ color: "var(--ink)" }}>
                  {rel.ece.toFixed(4)}</strong> — the average gap between what the model
                  promised and what happened, weighted by bucket size.</>}
              </p>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}

function FighterMeta({ f }: { f: Fighter }) {
  const n = Number(f.n_fights ?? 0);
  const elo = f.state.elo == null ? null : Number(f.state.elo);
  const age = f.dob
    ? ((Date.now() - new Date(f.dob).getTime()) / (365.25 * 24 * 3600 * 1000)).toFixed(0)
    : "?";
  return (
    <div className="muted" style={{ fontSize: 11.5, marginTop: 8, lineHeight: 1.7 }}>
      {n} pro fights{f.n_pre_ufc ? ` (${f.n_ufc} UFC, ${f.n_pre_ufc} pre-UFC)` : ""} · {age}y · {f.stance}
      {f.reach_cm ? ` · ${f.reach_cm.toFixed(0)}cm reach` : ""}
      {f.listed_lbs ? ` · ${f.listed_lbs.toFixed(0)} lbs` : ""}
      <br />
      {elo != null && <>Elo {elo.toFixed(0)} · </>}
      last fought {f.last_fight ?? "—"}
    </div>
  );
}
