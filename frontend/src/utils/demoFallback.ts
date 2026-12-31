import type { DriftTelemetryResponse, ScoredTransaction } from "../types";

export const INITIAL_DEMO_QUEUE: ScoredTransaction[] = [
  {
    tx_id: "TX_DEMO_9042",
    account_id: "ACC_0042",
    timestamp_epoch: 1799000120,
    amount_usd: 5850,
    country: "GB",
    home_country: "IN",
    device_id: "DEV_BURST_3",
    raw_ensemble_score: 0.942,
    calibrated_probability: 0.971,
    decision: "BLOCK",
    latency_ms: 11.4,
    top_3_reason_codes: [
      "5-min transaction velocity (4) increased risk (+2.14)",
      "Cross-border payment origin (1) increased risk (+1.48)",
      "Unseen device in last 24 hr (1) increased risk (+1.12)",
    ],
    shap_waterfall: [
      { feature: "tx_count_5m", label: "5-min velocity", value: 4, shap_contribution: 2.14, direction: "risk_up" },
      { feature: "is_cross_border", label: "Cross-border", value: 1, shap_contribution: 1.48, direction: "risk_up" },
      { feature: "is_new_device_24h", label: "New device", value: 1, shap_contribution: 1.12, direction: "risk_up" },
      { feature: "amount_usd", label: "Amount USD", value: 5850, shap_contribution: 0.89, direction: "risk_up" },
      { feature: "distinct_devices_1h", label: "Distinct devices 1h", value: 3, shap_contribution: 0.67, direction: "risk_up" },
      { feature: "sec_since_last_tx", label: "Time since last", value: 14, shap_contribution: 0.42, direction: "risk_up" },
    ],
    features: { amount_usd: 5850, tx_count_5m: 4, tx_count_1h: 5, distinct_devices_1h: 3, is_cross_border: 1 },
  },
  {
    tx_id: "TX_DEMO_9041",
    account_id: "ACC_0019",
    timestamp_epoch: 1799000040,
    amount_usd: 920,
    country: "IN",
    home_country: "IN",
    device_id: "DEV_0019_A",
    raw_ensemble_score: 0.032,
    calibrated_probability: 0.018,
    decision: "ALLOW",
    latency_ms: 8.9,
    top_3_reason_codes: [
      "Cross-border payment origin (0) reduced risk (-0.95)",
      "Unseen device in last 24 hr (0) reduced risk (-0.78)",
      "5-min transaction velocity (0) reduced risk (-0.61)",
    ],
    shap_waterfall: [
      { feature: "is_cross_border", label: "Cross-border", value: 0, shap_contribution: -0.95, direction: "risk_down" },
      { feature: "is_new_device_24h", label: "New device", value: 0, shap_contribution: -0.78, direction: "risk_down" },
      { feature: "tx_count_5m", label: "5-min velocity", value: 0, shap_contribution: -0.61, direction: "risk_down" },
      { feature: "amount_usd", label: "Amount USD", value: 920, shap_contribution: -0.22, direction: "risk_down" },
    ],
    features: { amount_usd: 920, tx_count_5m: 0, tx_count_1h: 1, distinct_devices_1h: 1, is_cross_border: 0 },
  },
];

export const DEMO_DRIFT: DriftTelemetryResponse = {
  sample_size: 120,
  overall_status: "OK",
  alerts: [],
  features: [
    {
      feature: "amount_usd",
      label: "amount_usd",
      psi: 0.0342,
      status: "OK",
      train_mean: 1120.4,
      live_mean: 1245.8,
      histogram: [
        { bin: "B1", train_pct: 20, live_pct: 18 },
        { bin: "B2", train_pct: 20, live_pct: 21 },
        { bin: "B3", train_pct: 20, live_pct: 22 },
        { bin: "B4", train_pct: 20, live_pct: 19 },
        { bin: "B5", train_pct: 20, live_pct: 20 },
      ],
    },
    {
      feature: "tx_count_5m",
      label: "tx_count_5m",
      psi: 0.0681,
      status: "OK",
      train_mean: 0.14,
      live_mean: 0.28,
      histogram: [
        { bin: "B1", train_pct: 84, live_pct: 79 },
        { bin: "B2", train_pct: 11, live_pct: 14 },
        { bin: "B3", train_pct: 5, live_pct: 7 },
      ],
    },
  ],
};

export function scoreDemoPayment(
  payload: {
    account_id: string;
    amount_usd: number;
    device_id: string;
    country: string;
    home_country: string;
  },
  priorCount5m: number
): ScoredTransaction {
  const isForeign = payload.country !== payload.home_country ? 1 : 0;
  const highAmt = payload.amount_usd > 2200 ? 1 : 0;
  const prob = Math.min(0.98, Math.max(0.02, 0.05 + priorCount5m * 0.24 + isForeign * 0.28 + highAmt * 0.26));
  const decision: "ALLOW" | "STEP_UP_OTP" | "BLOCK" =
    prob >= 0.5 ? "BLOCK" : prob >= 0.25 ? "STEP_UP_OTP" : "ALLOW";

  return {
    tx_id: `TX_SIM_${Math.floor(Math.random() * 90000 + 10000)}`,
    account_id: payload.account_id,
    timestamp_epoch: Date.now() / 1000,
    amount_usd: payload.amount_usd,
    country: payload.country,
    home_country: payload.home_country,
    device_id: payload.device_id,
    raw_ensemble_score: Math.round(prob * 1000) / 1000,
    calibrated_probability: Math.round(prob * 1000) / 1000,
    decision,
    latency_ms: 9.8,
    top_3_reason_codes: [
      `5-min transaction velocity (${priorCount5m}) ${priorCount5m > 0 ? "increased" : "reduced"} risk (${priorCount5m > 0 ? "+1.42" : "-0.55"})`,
      `Cross-border payment origin (${isForeign}) ${isForeign ? "increased" : "reduced"} risk (${isForeign ? "+1.18" : "-0.74"})`,
      `Transfer amount ($${payload.amount_usd}) ${highAmt ? "increased" : "reduced"} risk (${highAmt ? "+0.86" : "-0.19"})`,
    ],
    shap_waterfall: [
      { feature: "tx_count_5m", label: "5-min velocity", value: priorCount5m, shap_contribution: priorCount5m > 0 ? 1.42 : -0.55, direction: priorCount5m > 0 ? "risk_up" : "risk_down" },
      { feature: "is_cross_border", label: "Cross-border", value: isForeign, shap_contribution: isForeign ? 1.18 : -0.74, direction: isForeign ? "risk_up" : "risk_down" },
      { feature: "amount_usd", label: "Amount USD", value: payload.amount_usd, shap_contribution: highAmt ? 0.86 : -0.19, direction: highAmt ? "risk_up" : "risk_down" },
    ],
    features: { amount_usd: payload.amount_usd, tx_count_5m: priorCount5m, is_cross_border: isForeign },
  };
}
