"use client";
/**
 * How the fight ends. This is the panel the round-count control actually moves.
 *
 * The win probability deliberately does NOT change with distance -- measured on
 * the walk-forward, the calibration slope is 1.054 over three rounds and 0.895
 * over five with overlapping intervals, so championship distance does not
 * reliably amplify the favourite's edge. What it changes is the outcome mix:
 * 49% decisions over three rounds, 40% over five, 37% for non-title
 * five-rounders. Ten extra minutes is two more rounds of accumulated damage.
 */
import type { MethodBreakdown } from "@/lib/types";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export default function MethodPanel({
  method, nameA, nameB, rounds,
}: { method: MethodBreakdown; nameA: string; nameB: string; rounds: number }) {
  const share = (k: string, corner: string) =>
    method.by_outcome.find((o) => o.key === `${corner}_${k}`)?.p ?? 0;

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between",
                    alignItems: "baseline", marginBottom: 14 }}>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em",
                        color: "var(--ink-muted)" }}>
            ENDS INSIDE THE DISTANCE
          </div>
          <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-0.035em" }}>
            {pct(method.finish_prob)}
          </div>
        </div>
        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em",
                        color: "var(--ink-muted)" }}>
            GOES TO THE JUDGES
          </div>
          <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-0.035em",
                        color: "var(--ink-2)" }}>
            {pct(1 - method.finish_prob)}
          </div>
        </div>
      </div>

      {method.by_method.map((m) => {
        const a = share(m.key, "a");
        const b = share(m.key, "b");
        return (
          <div key={m.key} style={{ marginBottom: 13 }}>
            <div style={{ display: "flex", justifyContent: "space-between",
                          alignItems: "baseline", marginBottom: 5 }}>
              <div style={{ fontSize: 13.5, fontWeight: 600 }}>{m.label}</div>
              <div style={{ fontSize: 13.5, fontWeight: 700,
                            fontVariantNumeric: "tabular-nums" }}>{pct(m.p)}</div>
            </div>
            {/* Widths are the raw probabilities, so the three bars are directly
                comparable to each other and to the headline split. The grey
                remainder is the rest of the fight's probability mass. */}
            <div style={{ display: "flex", height: 10, gap: 2, overflow: "hidden" }}>
              <div style={{ width: `${a * 100}%`, background: "var(--corner-a)" }} />
              <div style={{ width: `${b * 100}%`, background: "var(--corner-b)" }} />
              <div style={{ flex: 1, background: "var(--surface-2, rgba(127,127,127,0.12))" }} />
            </div>
            <div className="muted" style={{ fontSize: 11, marginTop: 4,
                                            fontVariantNumeric: "tabular-nums" }}>
              {nameA} {pct(a)} · {nameB} {pct(b)}
            </div>
          </div>
        );
      })}

      <div className="muted" style={{ fontSize: 11.5, marginTop: 12 }}>
        Scheduled for {rounds} rounds. Switching to {rounds === 5 ? "three" : "five"} changes
        this breakdown, not the win probability — distance changes how a fight ends, not who
        wins it. Prediction only: the model loses to the prop market, so these are not bets.
      </div>
    </div>
  );
}
