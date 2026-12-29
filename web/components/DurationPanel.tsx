"use client";
/**
 * How long the fight lasts, and the prices that fall out of it.
 *
 * Four heads over the same feature row the winner model uses: a five-class
 * round distribution and three binaries for the round-total cuts. The binaries
 * are trained separately rather than read off the distribution because a round
 * total cuts at the MIDPOINT of a round -- "over 2.5" is 12:30, which splits
 * the round-3 bucket in half.
 *
 * Fair odds carry no bookmaker margin. They are what the price WOULD be if the
 * book took no cut, so a real line will always look worse. Measured on the
 * walk-forward the model is better calibrated than the prop market (ECE 0.018
 * vs 0.056) and less sharp, and it has NO measured edge over it. Read these to
 * understand a fight, not to beat a book.
 */
import { Fragment } from "react";
import type { DurationPanelData, DurationMarket } from "@/lib/types";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const clock = (m: number) =>
  `${Math.floor(m)}:${String(Math.round((m % 1) * 60)).padStart(2, "0")}`;
const sgn = (n: number | null) => (n === null ? "—" : n > 0 ? `+${n}` : `${n}`);

export default function DurationPanel({ duration }: { duration: DurationPanelData }) {
  const dist = duration.round_distribution ?? [];
  const peak = Math.max(...dist.map((d) => d.prob), 0.0001);

  // Degrade rather than crash if the API is serving an older payload shape.
  // This panel is optional by contract -- a version skew between a hot-reloaded
  // frontend and a still-warm backend must not take the whole page down.
  const mostLikely = duration.most_likely
    ?? dist.reduce((a, b) => (b.prob > a.prob ? b : a),
                   { label: "—", prob: 0 } as { label: string; prob: number });
  const medianMin = duration.median_minutes ?? duration.expected_minutes ?? 0;
  const meanMin = duration.expected_minutes ?? 0;
  if (dist.length === 0 || !duration.markets?.length) return null;
  const pairs = [
    ["over_15", "under_15"],
    ["over_25", "under_25"],
    ["distance", "finish"],
  ];
  const find = (k: string) => duration.markets.find((m) => m.key === k);

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between",
                    alignItems: "baseline", marginBottom: 4 }}>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em",
                        color: "var(--ink-muted)" }}>
            MOST LIKELY OUTCOME
          </div>
          <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-0.035em" }}>
            {mostLikely.label}
          </div>
        </div>
        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em",
                        color: "var(--ink-muted)" }}>
            AT
          </div>
          <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-0.035em",
                        fontFamily: "var(--mono)" }}>
            {pct(mostLikely.prob)}
          </div>
        </div>
      </div>
      <div style={{ fontSize: 12, color: "var(--ink-muted)", marginBottom: 20,
                    fontFamily: "var(--mono)" }}>
        median {clock(medianMin)} · mean {clock(meanMin)}
        {" "}of {duration.scheduled_rounds * 5}:00
        <span style={{ fontFamily: "var(--font)" }}>
          {" "}— the mean sits in the trough between the two humps of this
          distribution, so it lands on an outcome that rarely happens. Read the
          bars, not the average.
        </span>
      </div>

      {/* round distribution */}
      <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em",
                    color: "var(--ink-muted)", marginBottom: 8 }}>
        WHERE IT ENDS
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 5, marginBottom: 22 }}>
        {dist.map((d) => (
          <div key={d.label}
               style={{ display: "grid", gridTemplateColumns: "88px 1fr 56px",
                        gap: 10, alignItems: "center" }}>
            <span style={{ fontSize: 12, color: "var(--ink-2)" }}>{d.label}</span>
            <span style={{ height: 16, background: "var(--surface-2)" }}>
              <span style={{ display: "block", height: "100%",
                             width: `${(d.prob / peak) * 100}%`,
                             background: d.label === "Decision"
                               ? "var(--corner-a)" : "var(--corner-b)" }} />
            </span>
            <span style={{ fontSize: 12, textAlign: "right",
                           fontFamily: "var(--mono)" }}>{pct(d.prob)}</span>
          </div>
        ))}
      </div>

      {/* derived markets */}
      <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em",
                    color: "var(--ink-muted)", marginBottom: 8 }}>
        DERIVED MARKETS — FAIR ODDS, NO MARGIN
      </div>
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
          <thead>
            <tr style={{ borderBottom: "1px solid var(--border-strong)" }}>
              <th style={{ textAlign: "left", padding: "6px 8px 6px 0", fontWeight: 600,
                           fontSize: 11, letterSpacing: "0.06em",
                           color: "var(--ink-muted)" }}>MARKET</th>
              <th style={{ textAlign: "right", padding: "6px 8px", fontWeight: 600,
                           fontSize: 11, letterSpacing: "0.06em",
                           color: "var(--ink-muted)" }}>MODEL</th>
              <th style={{ textAlign: "right", padding: "6px 0 6px 8px", fontWeight: 600,
                           fontSize: 11, letterSpacing: "0.06em",
                           color: "var(--ink-muted)" }}>FAIR</th>
            </tr>
          </thead>
          <tbody>
            {pairs.map(([o, u], i) => (
              <Fragment key={o}>
                {[find(o), find(u)]
                  .filter((m): m is DurationMarket => !!m)
                  .map((m, k) => (
                  <tr key={m.key}
                      style={{ borderBottom: k === 1 && i < pairs.length - 1
                        ? "1px solid var(--border)" : "none" }}>
                    <td style={{ padding: "6px 8px 6px 0" }}>
                      <span style={{ fontWeight: k === 0 ? 600 : 400 }}>{m.label}</span>
                      <span style={{ color: "var(--ink-muted)", fontSize: 11,
                                     marginLeft: 8 }}>{m.sublabel}</span>
                    </td>
                    <td style={{ padding: "6px 8px", textAlign: "right",
                                 fontFamily: "var(--mono)" }}>{pct(m.prob)}</td>
                    <td style={{ padding: "6px 0 6px 8px", textAlign: "right",
                                 fontFamily: "var(--mono)",
                                 color: "var(--ink-2)" }}>{sgn(m.fair_odds ?? null)}</td>
                  </tr>
                ))}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>

      <div style={{ marginTop: 14, fontSize: 12, color: "var(--ink-muted)",
                    lineHeight: 1.5, borderLeft: "2px solid var(--warn)",
                    paddingLeft: 10 }}>
        {duration.note}
      </div>
    </div>
  );
}
