"use client";
import type { Fighter } from "@/lib/types";

type Row = {
  label: string;
  get: (f: Fighter) => number | null;
  fmt?: (v: number) => string;
  higherBetter?: boolean;
  group: string;
};

const s = (f: Fighter, k: string) => {
  const v = f.state[k];
  return v == null ? null : Number(v);
};

const ROWS: Row[] = [
  { group: "Rating", label: "Elo", get: (f) => s(f, "elo"), fmt: (v) => v.toFixed(0) },
  { group: "Rating", label: "Striking Elo", get: (f) => s(f, "elo_str"), fmt: (v) => v.toFixed(0) },
  { group: "Rating", label: "Grappling Elo", get: (f) => s(f, "elo_grp"), fmt: (v) => v.toFixed(0) },
  { group: "Rating", label: "Strength of schedule", get: (f) => s(f, "avg_opp_elo"), fmt: (v) => v.toFixed(0) },
  { group: "Rating", label: "UFC fights", get: (f) => s(f, "n_fights"), fmt: (v) => v.toFixed(0) },
  { group: "Rating", label: "Win rate", get: (f) => s(f, "win_pct"), fmt: pctf },

  { group: "Striking", label: "Sig. strikes landed /min", get: (f) => s(f, "slpm"), fmt: f2 },
  { group: "Striking", label: "Sig. strikes absorbed /min", get: (f) => s(f, "sapm"), fmt: f2, higherBetter: false },
  { group: "Striking", label: "Damage ratio", get: (f) => s(f, "damage_ratio"), fmt: f2 },
  { group: "Striking", label: "Striking accuracy", get: (f) => s(f, "str_acc"), fmt: pctf },
  { group: "Striking", label: "Striking defense", get: (f) => s(f, "str_def"), fmt: pctf },
  { group: "Striking", label: "Knockdowns /15 min", get: (f) => s(f, "kd_per15"), fmt: f2 },

  { group: "Grappling", label: "Takedowns /15 min", get: (f) => s(f, "td_per15"), fmt: f2 },
  { group: "Grappling", label: "Takedown accuracy", get: (f) => s(f, "td_acc"), fmt: pctf },
  { group: "Grappling", label: "Takedown defense", get: (f) => s(f, "td_def"), fmt: pctf },
  { group: "Grappling", label: "Sub attempts /15 min", get: (f) => s(f, "sub_att_per15"), fmt: f2 },
  { group: "Grappling", label: "Ground control %", get: (f) => s(f, "ctrl_pct"), fmt: pctf },
  { group: "Grappling", label: "Control conceded %", get: (f) => s(f, "ctrl_conceded_pct"), fmt: pctf, higherBetter: false },

  { group: "Durability", label: "Finish rate", get: (f) => s(f, "finish_rate"), fmt: pctf },
  { group: "Durability", label: "Late-round finish rate", get: (f) => s(f, "late_finish_rate"), fmt: pctf },
  { group: "Durability", label: "KO-loss rate (chin)", get: (f) => s(f, "ko_loss_rate"), fmt: pctf, higherBetter: false },
  { group: "Durability", label: "KO losses, last 3 yrs", get: (f) => s(f, "ko_losses_3y"), fmt: (v) => v.toFixed(0), higherBetter: false },
  { group: "Durability", label: "Cardio ratio (R3+ vs R1)", get: (f) => s(f, "cardio_ratio"), fmt: f2 },
  { group: "Durability", label: "Career octagon minutes", get: (f) => s(f, "career_mins"), fmt: (v) => v.toFixed(0) },

  { group: "Physical", label: "Age", get: (f) => age(f), fmt: (v) => v.toFixed(1), higherBetter: false },
  { group: "Physical", label: "Height (cm)", get: (f) => f.height_cm, fmt: (v) => v.toFixed(0) },
  { group: "Physical", label: "Reach (cm)", get: (f) => f.reach_cm, fmt: (v) => v.toFixed(0) },
  { group: "Physical", label: "Walk-around weight (lbs)", get: (f) => f.listed_lbs, fmt: (v) => v.toFixed(0) },
  { group: "Physical", label: "Days since last fight", get: (f) => s(f, "layoff_days"), fmt: (v) => v.toFixed(0), higherBetter: false },
];

function f2(v: number) { return v.toFixed(2); }
function pctf(v: number) { return `${(v * 100).toFixed(0)}%`; }
function age(f: Fighter): number | null {
  if (!f.dob) return null;
  return (Date.now() - new Date(f.dob).getTime()) / (365.25 * 24 * 3600 * 1000);
}

export default function StatCompare({ a, b }: { a: Fighter; b: Fighter }) {
  const groups = Array.from(new Set(ROWS.map((r) => r.group)));
  return (
    <div>
      {groups.map((g) => (
        <div key={g} style={{ marginBottom: 18 }}>
          <div style={{ fontSize: 10.5, fontWeight: 700, letterSpacing: "0.09em",
                        textTransform: "uppercase", color: "var(--ink-muted)",
                        margin: "0 0 6px" }}>{g}</div>
          {ROWS.filter((r) => r.group === g).map((r) => {
            const va = r.get(a), vb = r.get(b);
            const hb = r.higherBetter !== false;
            const both = va != null && vb != null;
            const aWin = both && (hb ? va! > vb! : va! < vb!);
            const bWin = both && (hb ? vb! > va! : vb! < va!);
            const f = r.fmt ?? ((v: number) => `${v}`);
            return (
              <div className="statline" key={r.label}>
                <div className={`l ${aWin ? "win" : "muted"}`}
                     style={aWin ? { color: "var(--corner-a)" } : undefined}>
                  {va == null ? "—" : f(va)}
                </div>
                <div className="mid">{r.label}</div>
                <div className={`r ${bWin ? "win" : "muted"}`}
                     style={bWin ? { color: "var(--corner-b)" } : undefined}>
                  {vb == null ? "—" : f(vb)}
                </div>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}
