"use client";
/** The headline number. Two stacked probabilities with a 2px surface gap. */
export default function ProbBar({
  nameA, nameB, pA,
}: { nameA: string; nameB: string; pA: number }) {
  const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
  const aWins = pA >= 0.5;
  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 9 }}>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em", color: "var(--ink-muted)" }}>
            RED CORNER
          </div>
          <div style={{ fontSize: 17, fontWeight: 650, letterSpacing: "-0.02em" }}>{nameA}</div>
        </div>
        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em", color: "var(--ink-muted)" }}>
            BLUE CORNER
          </div>
          <div style={{ fontSize: 17, fontWeight: 650, letterSpacing: "-0.02em" }}>{nameB}</div>
        </div>
      </div>

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 7 }}>
        <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-0.035em",
                      color: aWins ? "var(--corner-a)" : "var(--ink-2)" }}>
          {pct(pA)}
        </div>
        <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-0.035em",
                      color: !aWins ? "var(--corner-b)" : "var(--ink-2)" }}>
          {pct(1 - pA)}
        </div>
      </div>

      <div style={{ display: "flex", height: 12, gap: 2, overflow: "hidden" }}>
        <div style={{ width: `${pA * 100}%`, background: "var(--corner-a)" }} />
        <div style={{ width: `${(1 - pA) * 100}%`, background: "var(--corner-b)" }} />
      </div>

      <div className="muted" style={{ fontSize: 11.5, marginTop: 9 }}>
        Fair moneyline (no vig): {americanOdds(pA)} / {americanOdds(1 - pA)} · you need a
        book offering longer than that for the bet to have positive expected value.
      </div>
    </div>
  );
}

function americanOdds(p: number): string {
  if (p <= 0 || p >= 1) return "—";
  const v = p >= 0.5 ? -Math.round((100 * p) / (1 - p)) : Math.round((100 * (1 - p)) / p);
  return v > 0 ? `+${v}` : `${v}`;
}
