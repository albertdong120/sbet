"use client";
/**
 * SHAP contribution plot -- a diverging horizontal bar chart.
 *
 * Each bar is one feature's push on the log-odds. Right/blue pushes toward the
 * red-corner fighter, left/red pushes toward the blue-corner fighter. Bars sum
 * exactly to (final logit - base logit), which is what makes this a SHAP plot
 * rather than a feature-importance chart: it explains THIS fight, not the model
 * in general.
 */
import { useTooltip, Tooltip } from "./Tooltip";
import type { Contribution } from "@/lib/types";

const W = 760;
const ROW_H = 26;
const PAD = { t: 8, r: 74, b: 30, l: 196 };
const BAR_H = 13;

export default function ShapPlot({
  contributions,
  nameA,
  nameB,
  max = 12,
}: {
  contributions: Contribution[];
  nameA: string;
  nameB: string;
  max?: number;
}) {
  const { tip, show, hide } = useTooltip();
  const rows = contributions.slice(0, max);
  const H = PAD.t + rows.length * ROW_H + PAD.b;
  const plotW = W - PAD.l - PAD.r;
  const cx = PAD.l + plotW / 2;

  const peak = Math.max(0.12, ...rows.map((r) => Math.abs(r.shap)));
  const scale = (v: number) => (v / peak) * (plotW / 2);

  const ticks = [-peak, -peak / 2, 0, peak / 2, peak];

  return (
    <div className="chart-wrap">
      <div className="chart-legend">
        <span><i className="legend-key" style={{ background: "var(--corner-a)" }} />favours {nameA}</span>
        <span><i className="legend-key" style={{ background: "var(--corner-b)" }} />favours {nameB}</span>
        <span className="muted">bars sum to the model&apos;s total log-odds</span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} role="img"
           aria-label="SHAP contribution plot">
        {/* gridlines */}
        {ticks.map((t, i) => (
          <line key={i} x1={cx + scale(t)} x2={cx + scale(t)} y1={PAD.t}
                y2={H - PAD.b} stroke="var(--grid)" strokeWidth={1} />
        ))}
        {/* zero baseline */}
        <line x1={cx} x2={cx} y1={PAD.t} y2={H - PAD.b}
              stroke="var(--axis)" strokeWidth={1.5} />

        {rows.map((c, i) => {
          const y = PAD.t + i * ROW_H + (ROW_H - BAR_H) / 2;
          const w = Math.abs(scale(c.shap));
          const pos = c.shap >= 0;
          const x = pos ? cx : cx - w;
          const fill = pos ? "var(--corner-a)" : "var(--corner-b)";
          const label = `${c.shap > 0 ? "+" : ""}${c.shap.toFixed(3)}`;
          const inside = w > 52;
          return (
            <g key={c.key}
               onMouseMove={(e) =>
                 show(e, c.label, [
                   `group: ${c.group}`,
                   `raw value: ${c.raw}`,
                   `log-odds push: ${label}`,
                   `toward: ${pos ? nameA : nameB}`,
                 ])
               }
               onMouseLeave={hide}>
              {/* generous hit target */}
              <rect x={PAD.l - 190} y={PAD.t + i * ROW_H} width={W - 12} height={ROW_H}
                    fill="transparent" />
              <text x={PAD.l - 12} y={y + BAR_H / 2 + 4} textAnchor="end"
                    fontSize={11.5} fill="var(--ink-2)">
                {c.label.length > 27 ? c.label.slice(0, 26) + "…" : c.label}
              </text>
              <rect x={x} y={y} width={Math.max(w, 1.5)} height={BAR_H} fill={fill} />
              {/*
                Long bars would push their value label into the feature-name
                gutter, so those get the label set inside the bar instead. Short
                bars keep it outside where there is room.
              */}
              <text
                x={inside ? (pos ? cx + w - 7 : cx - w + 7) : pos ? cx + w + 8 : cx - w - 8}
                y={y + BAR_H / 2 + 4}
                textAnchor={inside ? (pos ? "end" : "start") : pos ? "start" : "end"}
                fontSize={11}
                fontWeight={inside ? 600 : 400}
                fill={inside ? "var(--surface)" : "var(--ink-2)"}
                style={{ fontVariantNumeric: "tabular-nums" }}>
                {label}
              </text>
            </g>
          );
        })}

        {/* x axis */}
        <line x1={PAD.l} x2={W - PAD.r} y1={H - PAD.b + 2} y2={H - PAD.b + 2}
              stroke="var(--axis)" strokeWidth={1} />
        {ticks.map((t, i) => (
          <text key={i} x={cx + scale(t)} y={H - PAD.b + 17} textAnchor="middle"
                fontSize={10.5} fill="var(--ink-muted)"
                style={{ fontVariantNumeric: "tabular-nums" }}>
            {t === 0 ? "0" : t.toFixed(2)}
          </text>
        ))}
      </svg>
      <Tooltip tip={tip} />
    </div>
  );
}
