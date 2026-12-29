export type FighterState = Record<string, number | null>;

export type Fighter = {
  id: string;
  name: string;
  record: string;
  wins: number;
  losses: number;
  n_fights: number;
  n_ufc: number;
  n_pre_ufc: number;
  last_fight: string | null;
  div_ordinal: number | null;
  div_counts: Record<string, number>;
  is_womens: boolean;
  height_cm: number | null;
  reach_cm: number | null;
  listed_lbs: number | null;
  stance: string;
  dob: string | null;
  state: FighterState;
};

export type Contribution = {
  key: string; label: string; group: string;
  raw: number | null; shap: number;
};

export type MethodSplit = { key: string; label: string; p: number };
export type MethodOutcome = { key: string; corner: string; method: string; p: number };
/** Six-class winner x method model. Optional: the API omits it if the
 *  method artifacts are not deployed. This is what the round-count control
 *  moves -- prob_a stays put with distance, by design. */
export type MethodBreakdown = {
  by_method: MethodSplit[];
  by_outcome: MethodOutcome[];
  finish_prob: number;
  winner_check: number;
  note: string;
};

export type PredictResult = {
  prob_a: number; prob_b: number;
  logit: number; base_logit: number;
  features: Contribution[];
  context: Record<string, unknown>;
  model_version: string;
  is_placeholder: boolean;
  method?: MethodBreakdown;
  duration?: DurationPanelData;
  scope?: ScopeCheck;
};

export type Prediction = {
  id: string | null; created_at: string | null;
  a: Fighter; b: Fighter; result: PredictResult;
};

export type ReliabilityBin = {
  lo: number; hi: number; predicted: number; observed: number;
  n: number; ci_lo: number; ci_hi: number;
};

export type Reliability = {
  bins: ReliabilityBin[]; ece: number; n: number;
  is_placeholder: boolean; method: string;
};

export type Metrics = {
  n: number | null; log_loss: number | null; brier: number | null;
  auc: number | null; accuracy: number | null; ece: number | null;
};

export type MarketRow = Metrics & { model: string };
export type RoiRow = {
  threshold: number | string; n: number; roi_pct: number; ci95: number;
  ci_lo?: number; ci_hi?: number; win_rate?: number; p_lose?: number;
};
export type PriceBand = { band: string; n: number; model: number; market: number; actual: number };
export type YearRow = Metrics & { year: number };

export type ModelInfo = {
  version: string; is_placeholder: boolean; algorithm: string;
  trained_at: string | null; data_through: string; train_window: string;
  n_features: number; n_candidate_features: number; n_fighters: number;
  hyperparameters: Record<string, number>;
  features: string[];
  metrics: Metrics;
  baselines: (Metrics & { model: string })[];
  market: MarketRow[];
  betting_roi: RoiRow[];
  price_bands: PriceBand[];
  by_year: YearRow[];
  note: string;
};

export type Importance = {
  permutation: { key: string; label: string; group: string;
                 delta_logloss: number; sd: number; in_model: boolean }[];
  groups: { group: string; n_feats: number; val_logloss: number; damage: number }[];
};

export type AnalysisRow = {
  id: string; created_at: string; sport: string;
  a_name: string; b_name: string; prob_a: number; model_version: string;
};

/** Duration model. Optional: the API omits it if the duration artifacts are
 *  not deployed, same contract as the method panel. */
export type RoundBucket = { label: string; prob: number; ends_at_minutes: number };
export type DurationMarket = {
  key: string; label: string; sublabel: string;
  prob: number; fair_odds: number | null;
};
export type DurationPanelData = {
  round_distribution: RoundBucket[];
  markets: DurationMarket[];
  /** absent when the API is serving a pre-mode payload; the panel falls back */
  most_likely?: { label: string; prob: number };
  median_minutes?: number;
  expected_minutes: number;
  expected_rounds: number;
  scheduled_rounds: number;
  note: string;
  measured?: Record<string, unknown>;
};

/** Out-of-distribution guard. `extrapolated` means the matchup is outside the
 *  model's evidence -- see pipeline/ood_check.py and docs/SPEC.md section 20. */
export type ScopeCheck = {
  status: "in_range" | "sparse" | "extrapolated";
  reasons: string[];
  confidence_note: string;
};


/** Per-feature weighting audit. Optional: the API returns available=false when
 *  the audit artifacts are not present, and the page says so rather than 500ing. */
export type AuditScreenRow = {
  feature: string; test?: string; axis?: string;
  coef?: number; coef_ko?: number; coef_sub?: number;
  lo?: number; hi?: number; p: number; q_value: number; loyo?: number;
};
export type AuditInteractRow = { x: string; m: string; k: number; p: number; q_value: number };
export type AuditLofoRow = { feature: string; ll: number; damage: number };
export type AuditVerifyRow = {
  feature: string; p_bare: number; p_year: number; loyo: number; verdict: string;
};
export type AuditReport = {
  available: boolean;
  winner: { screen: AuditScreenRow[]; interactions: AuditInteractRow[];
            lofo: AuditLofoRow[]; n_flagged: number };
  method: { screen: AuditScreenRow[]; verify: AuditVerifyRow[];
            lofo: AuditLofoRow[]; n_flagged: number };
  headline: Record<string, number>;
  note: string;
};
