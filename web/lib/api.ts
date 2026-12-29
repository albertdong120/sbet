import type {
  Fighter, Prediction, Reliability, AnalysisRow, ModelInfo, Importance,
  AuditReport,
} from "./types";

const BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8717";

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}${path}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} on ${path}`);
  return r.json();
}

export type BoutContext = {
  div_ordinal?: number | null;
  sched_rounds?: number;
  is_title?: boolean;
  is_catchweight?: boolean;
  altitude_m?: number;
};

export const api = {
  base: BASE,
  sports: () => get<{ id: string; name: string; status: string; note: string }[]>("/api/sports"),
  fighters: () => get<{ divisions: Record<string, string>; data_through: string;
                        count: number; fighters: Fighter[] }>("/api/ufc/fighters"),
  reliability: () => get<Reliability>("/api/ufc/reliability"),
  modelInfo: () => get<ModelInfo>("/api/ufc/model"),
  importance: () => get<Importance>("/api/ufc/importance"),
  audit: () => get<AuditReport>("/api/ufc/audit"),
  analyses: (sport?: string) =>
    get<{ analyses: AnalysisRow[] }>(`/api/analyses${sport ? `?sport=${sport}` : ""}`),
  analysis: (id: string) => get<Prediction>(`/api/analyses/${id}`),
  predict: async (a_id: string, b_id: string, context?: BoutContext): Promise<Prediction> => {
    const r = await fetch(`${BASE}/api/ufc/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ a_id, b_id, save: true, context }),
    });
    if (!r.ok) throw new Error(await r.text());
    return r.json();
  },
};
