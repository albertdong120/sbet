"use client";
/**
 * Reliability (calibration) curve, with sample-size-aware error bars.
 *
 * x = what the model said, y = what actually happened, in equal-frequency
 * buckets. The dashed diagonal is perfect honesty. The vertical bar on each
 * point is a 95% Wilson interval: if the diagonal passes through the bar, that
 * bucket is calibrated as far as this much data can tell. A point that looks
 * "off" with only 40 fights behind it is noise, not miscalibration -- which is
 * exactly what the bars are there to stop you concluding.
 */
import { useTooltip, Tooltip } from "./Tooltip";
import type { Reliability } from "@/lib/types";

const W = 500, H = 420;
const PAD = { t: 14, r: 18, b: 46, l: 50 };

export default function ReliabilityCurve({ data }: { data: Reliability }) {
  const { tip, show, hide } = useTooltip();
  const iw = W - PAD.l - PAD.r, ih = H - PAD.t - PAD.b;
  const x = (v: number) => PAD.l + v * iw;
  const y = (v: number) => PAD.t + (1 - v) * ih;
  const pts = data.bins.map((b) => ({ ...b, px: x(b.predicted), py: y(b.observed) }));
  const path = pts.map((p, i) => `${i ? "L" : "M"}${p.px.toFixed(1)},${p.py.toFixed(1)}`).join(" ");
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const inCI = (b: typeof pts[number]) => b.predicted >= b.ci_lo && b.predicted <= b.ci_hi;
  const offCount = pts.filter((p) => !inCI(p)).length;

  return (
    <div className="chart-wrap">
      <div className="chart-legend">
        <span><i className="legend-key" style={{ background: "var(--corner-a)" }} />model</span>
        <span>
          <i className="legend-key" style={{
            background: "repeating-linear-gradient(90deg,var(--axis) 0 4px,transparent 4px 7px)" }} />
          perfectly calibrated
        </span>
        <span className="muted" style={{ fontVariantNumeric: "tabular-nums" }}>
          ECE {data.ece.toFixed(4)} · n={data.n.toLocaleString()} ·{" "}
          {offCount === 0 ? "every bucket within its 95% interval" : `${offCount} bucket(s) off`}
        </span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} role="img"
           aria-label="Reliability curve">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={PAD.t} y2={H - PAD.b} stroke="var(--grid)" strokeWidth={1} />
            <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} stroke="var(--grid)" strokeWidth={1} />
          </g>
        ))}

        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="var(--axis)"
              strokeWidth={2} strokeDasharray="5 4" />

        {/* 95% Wilson intervals */}
        {pts.map((p, i) => (
          <line key={`ci-${i}`} x1={p.px} x2={p.px} y1={y(p.ci_lo)} y2={y(p.ci_hi)}
                stroke="var(--corner-a)" strokeOpacity={0.35} strokeWidth={7}
                strokeLinecap="round" />
        ))}

        <path d={path} fill="none" stroke="var(--corner-a)" strokeWidth={2}
              strokeLinejoin="round" strokeLinecap="round" />

        {pts.map((p, i) => (
          <g key={i}
             onMouseMove={(e) => show(e,
               `${(p.lo * 100).toFixed(0)}–${(p.hi * 100).toFixed(0)}% bucket`, [
                 `model said:   ${(p.predicted * 100).toFixed(1)}%`,
                 `actually won: ${(p.observed * 100).toFixed(1)}%`,
                 `95% interval: ${(p.ci_lo * 100).toFixed(1)}–${(p.ci_hi * 100).toFixed(1)}%`,
                 `fights: ${p.n}`,
                 inCI(p) ? "calibrated" : "significantly off",
               ])}
             onMouseLeave={hide}>
            <circle cx={p.px} cy={p.py} r={13} fill="transparent" />
            <circle cx={p.px} cy={p.py} r={5}
                    fill={inCI(p) ? "var(--corner-a)" : "var(--crit)"}
                    stroke="var(--surface)" strokeWidth={2} />
          </g>
        ))}

        {ticks.map((t) => (
          <g key={`lab-${t}`}>
            <text x={x(t)} y={H - PAD.b + 17} textAnchor="middle" fontSize={10.5}
                  fill="var(--ink-muted)" style={{ fontVariantNumeric: "tabular-nums" }}>
              {(t * 100).toFixed(0)}%
            </text>
            <text x={PAD.l - 9} y={y(t) + 3.5} textAnchor="end" fontSize={10.5}
                  fill="var(--ink-muted)" style={{ fontVariantNumeric: "tabular-nums" }}>
              {(t * 100).toFixed(0)}%
            </text>
          </g>
        ))}
        <text x={PAD.l + iw / 2} y={H - 6} textAnchor="middle" fontSize={11}
              fill="var(--ink-2)">predicted win probability</text>
        <text x={13} y={PAD.t + ih / 2} textAnchor="middle" fontSize={11} fill="var(--ink-2)"
              transform={`rotate(-90 13 ${PAD.t + ih / 2})`}>observed win rate</text>
      </svg>
      <Tooltip tip={tip} />
    </div>
  );
}
