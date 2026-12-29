"use client";
import { useState, useCallback } from "react";

export type TipState = { x: number; y: number; title: string; rows: string[] } | null;

export function useTooltip() {
  const [tip, setTip] = useState<TipState>(null);
  const show = useCallback(
    (e: { clientX: number; clientY: number }, title: string, rows: string[]) =>
      setTip({ x: e.clientX, y: e.clientY, title, rows }),
    []
  );
  const hide = useCallback(() => setTip(null), []);
  return { tip, show, hide };
}

export function Tooltip({ tip }: { tip: TipState }) {
  if (!tip) return null;
  return (
    <div
      className="tooltip"
      style={{
        left: Math.min(tip.x + 14, (typeof window !== "undefined" ? window.innerWidth : 1200) - 280),
        top: tip.y + 14,
      }}
    >
      <div className="t-title">{tip.title}</div>
      {tip.rows.map((r, i) => (
        <div className="t-row" key={i}>{r}</div>
      ))}
    </div>
  );
}
