export interface ShapDriver {
  feature: string;
  label: string;
  value: number;
  shap_contribution: number;
  direction: "risk_up" | "risk_down";
}

export interface ScoredTransaction {
  tx_id: string;
  account_id: string;
  timestamp_epoch: number;
  amount_usd: number;
  country: string;
  home_country: string;
  device_id: string;
  raw_ensemble_score: number;
  calibrated_probability: number;
  decision: "ALLOW" | "STEP_UP_OTP" | "BLOCK";
  latency_ms: number;
  top_3_reason_codes: string[];
  shap_waterfall: ShapDriver[];
  features: Record<string, number>;
  analyst_label?: string | null;
  analyst_notes?: string | null;
}

export interface DriftFeatureReport {
  feature: string;
  label: string;
  psi: number;
  status: "OK" | "WARN" | "DRIFT_ALERT";
  train_mean: number;
  live_mean: number;
  histogram: Array<{ bin: string; train_pct: number; live_pct: number }>;
}

export interface DriftTelemetryResponse {
  sample_size: number;
  overall_status: string;
  alerts: Array<{ feature: string; psi: number; severity: string }>;
  features: DriftFeatureReport[];
}
