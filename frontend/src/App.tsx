import { useEffect, useState } from "react";
import {
  Activity,
  AlertOctagon,
  BarChart3,
  CheckCircle2,
  Flame,
  Gauge,
  Send,
  Shield,
  ShieldAlert,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { DEMO_DRIFT, INITIAL_DEMO_QUEUE, scoreDemoPayment } from "./utils/demoFallback";
import type { DriftTelemetryResponse, ScoredTransaction } from "./types";

const API_BASE = "";

export function App() {
  const [queue, setQueue] = useState<ScoredTransaction[]>(INITIAL_DEMO_QUEUE);
  const [selectedTx, setSelectedTx] = useState<ScoredTransaction | null>(INITIAL_DEMO_QUEUE[0]);
  const [filterDecision, setFilterDecision] = useState<string>("ALL");
  const [distribution, setDistribution] = useState<Record<string, number>>({
    ALLOW: 1,
    STEP_UP_OTP: 0,
    BLOCK: 1,
  });
  const [p95Latency, setP95Latency] = useState<number>(11.4);
  const [drift, setDrift] = useState<DriftTelemetryResponse | null>(DEMO_DRIFT);
  const [activeTab, setActiveTab] = useState<"triage" | "drift">("triage");
  const [submitting, setSubmitting] = useState(false);
  const [demoMode, setDemoMode] = useState(false);

  const [simAccount, setSimAccount] = useState("ACC_0042");
  const [simAmount, setSimAmount] = useState("2450");
  const [simCountry, setSimCountry] = useState("GB");
  const [simDevice, setSimDevice] = useState("DEV_NEW_99");

  const refreshData = async (decisionFilter = filterDecision) => {
    try {
      const [qRes, dRes] = await Promise.all([
        fetch(`${API_BASE}/api/v1/triage?decision=${decisionFilter}&limit=50`),
        fetch(`${API_BASE}/api/v1/drift?limit=200`),
      ]);
      if (qRes.ok && dRes.ok) {
        const qd = await qRes.json();
        setQueue(qd.items ?? []);
        setDistribution(qd.distribution ?? { ALLOW: 0, STEP_UP_OTP: 0, BLOCK: 0 });
        setP95Latency(qd.p95_latency_ms ?? 0);
        if (!selectedTx && qd.items?.length > 0) setSelectedTx(qd.items[0]);
        setDrift(await dRes.json());
        setDemoMode(false);
        return;
      }
    } catch {
      // Static preview fallback
    }
    setDemoMode(true);
  };

  useEffect(() => {
    refreshData(filterDecision);
  }, [filterDecision]);

  const simulatePayment = async (burstMode = false) => {
    setSubmitting(true);
    try {
      const count = burstMode ? 4 : 1;
      let latest: ScoredTransaction | null = null;
      const baseTs = Date.now() / 1000;
      for (let i = 0; i < count; i++) {
        const bodyPayload = {
          account_id: simAccount,
          timestamp_epoch: baseTs + i * 2.5,
          amount_usd: burstMode ? 1200 + i * 1650 : Number(simAmount) || 450,
          device_id: burstMode ? `DEV_BURST_${i}` : simDevice,
          ip_address: burstMode ? `198.51.100.${10 + i}` : "198.51.100.44",
          country: simCountry,
          home_country: "IN",
        };
        try {
          const res = await fetch(`${API_BASE}/api/v1/score`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(bodyPayload),
          });
          if (res.ok) {
            latest = await res.json();
            continue;
          }
        } catch {
          // fallback below
        }
        setDemoMode(true);
        const simulated = scoreDemoPayment(bodyPayload, i);
        latest = simulated;
        setQueue((prev) => [simulated, ...prev]);
        setDistribution((prev) => ({
          ...prev,
          [simulated.decision]: (prev[simulated.decision] ?? 0) + 1,
        }));
      }
      if (latest) setSelectedTx(latest);
      if (!demoMode) await refreshData(filterDecision);
    } finally {
      setSubmitting(false);
    }
  };

  const submitFeedback = async (
    txId: string,
    label: "CONFIRMED_FRAUD" | "FALSE_POSITIVE" | "LEGITIMATE"
  ) => {
    try {
      const res = await fetch(`${API_BASE}/api/v1/triage/${txId}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label, notes: `Analyst marked ${label}` }),
      });
      if (res.ok) {
        setSelectedTx(await res.json());
        await refreshData(filterDecision);
        return;
      }
    } catch {
      // fallback
    }
    setQueue((prev) =>
      prev.map((tx) => (tx.tx_id === txId ? { ...tx, analyst_label: label } : tx))
    );
    if (selectedTx?.tx_id === txId) {
      setSelectedTx({ ...selectedTx, analyst_label: label });
    }
  };

  const displayedQueue =
    filterDecision === "ALL" ? queue : queue.filter((q) => q.decision === filterDecision);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800/80 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-500/15 ring-1 ring-sky-500/40">
              <Shield className="h-5 w-5 text-sky-400" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-white">
                RiskShield <span className="text-sky-400">Engine</span>
              </h1>
              <p className="text-xs text-slate-400">
                Zero-Skew Redis ZSET Feature Store · Calibrated XGB+LGBM · Real-Time SHAP
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {demoMode && (
              <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 font-mono text-sky-300">
                Interactive Preview Mode
              </span>
            )}
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-emerald-300">
              <Gauge className="h-3.5 w-3.5" /> p95: {p95Latency.toFixed(1)} ms (&lt;45ms SLO)
            </span>
            <button
              type="button"
              onClick={() => setActiveTab("triage")}
              className={`rounded-lg px-3 py-1.5 font-semibold transition ${
                activeTab === "triage"
                  ? "bg-sky-500 text-slate-950"
                  : "border border-slate-700 text-slate-300 hover:bg-slate-800"
              }`}
            >
              Triage &amp; SHAP
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("drift")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold transition ${
                activeTab === "drift"
                  ? "bg-sky-500 text-slate-950"
                  : "border border-slate-700 text-slate-300 hover:bg-slate-800"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              PSI Drift ({drift?.overall_status ?? "--"})
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-6">
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="grid grid-cols-3 gap-3 lg:col-span-5">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-4">
              <div className="text-xs text-emerald-300">ALLOW</div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">
                {distribution.ALLOW ?? 0}
              </div>
            </div>
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/5 p-4">
              <div className="text-xs text-amber-300">STEP-UP OTP</div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">
                {distribution.STEP_UP_OTP ?? 0}
              </div>
            </div>
            <div className="rounded-xl border border-red-500/30 bg-red-500/5 p-4">
              <div className="text-xs text-red-300">BLOCK</div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">
                {distribution.BLOCK ?? 0}
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-7">
            <div className="mb-2 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-300">
              <span>Live Tuition Transfer Simulator (Updates Redis ZSETs)</span>
              <span className="font-mono text-[11px] text-slate-500">Home: IN</span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <input
                value={simAccount}
                onChange={(e) => setSimAccount(e.target.value)}
                placeholder="Account ID"
                className="w-28 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs"
              />
              <input
                value={simAmount}
                onChange={(e) => setSimAmount(e.target.value)}
                placeholder="USD"
                type="number"
                className="w-24 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs"
              />
              <input
                value={simDevice}
                onChange={(e) => setSimDevice(e.target.value)}
                placeholder="Device"
                className="w-32 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs"
              />
              <select
                value={simCountry}
                onChange={(e) => setSimCountry(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs"
              >
                <option value="IN">IN (Domestic)</option>
                <option value="GB">GB (Foreign)</option>
                <option value="US">US (Foreign)</option>
                <option value="AE">AE (Foreign)</option>
              </select>
              <button
                type="button"
                disabled={submitting}
                onClick={() => simulatePayment(false)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5" /> Score Event
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => simulatePayment(true)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/15 px-3 py-1.5 text-xs font-semibold text-red-300 hover:bg-red-500/25 disabled:opacity-50"
              >
                <Flame className="h-3.5 w-3.5" /> Simulate Velocity Burst (4x)
              </button>
            </div>
          </div>
        </div>

        {activeTab === "triage" ? (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-5">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Risk Operations Triage Queue
                </h2>
                <select
                  value={filterDecision}
                  onChange={(e) => setFilterDecision(e.target.value)}
                  className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs"
                >
                  <option value="ALL">All Decisions</option>
                  <option value="BLOCK">BLOCK</option>
                  <option value="STEP_UP_OTP">STEP_UP_OTP</option>
                  <option value="ALLOW">ALLOW</option>
                </select>
              </div>
              <div className="max-h-[480px] space-y-2 overflow-y-auto pr-1">
                {displayedQueue.map((tx) => (
                  <button
                    key={tx.tx_id}
                    type="button"
                    onClick={() => setSelectedTx(tx)}
                    className={`w-full rounded-lg border p-3 text-left text-xs transition ${
                      selectedTx?.tx_id === tx.tx_id
                        ? "border-sky-500 bg-sky-500/10"
                        : "border-slate-800 bg-slate-950/70 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold text-white">
                        {tx.account_id} · ${tx.amount_usd.toFixed(0)}
                      </span>
                      <span
                        className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold ${
                          tx.decision === "BLOCK"
                            ? "bg-red-500/20 text-red-300"
                            : tx.decision === "STEP_UP_OTP"
                              ? "bg-amber-500/20 text-amber-300"
                              : "bg-emerald-500/20 text-emerald-300"
                        }`}
                      >
                        {tx.decision} ({(tx.calibrated_probability * 100).toFixed(1)}%)
                      </span>
                    </div>
                    <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-slate-500">
                      <span>
                        {tx.tx_id} · {tx.country} · {tx.latency_ms}ms
                      </span>
                      {tx.analyst_label && <span className="text-sky-300">{tx.analyst_label}</span>}
                    </div>
                  </button>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-7">
              {selectedTx ? (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                    <div>
                      <h2 className="text-sm font-bold text-white">
                        {selectedTx.tx_id} — SHAP Waterfall Attribution
                      </h2>
                      <p className="font-mono text-xs text-slate-400">
                        Calibrated Risk: {(selectedTx.calibrated_probability * 100).toFixed(2)}% ·
                        Decision: {selectedTx.decision} · {selectedTx.latency_ms} ms
                      </p>
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => submitFeedback(selectedTx.tx_id, "CONFIRMED_FRAUD")}
                        className="inline-flex items-center gap-1 rounded border border-red-500/40 bg-red-500/15 px-2.5 py-1 text-xs font-semibold text-red-300 hover:bg-red-500/25"
                      >
                        <AlertOctagon className="h-3.5 w-3.5" /> Confirm Fraud
                      </button>
                      <button
                        type="button"
                        onClick={() => submitFeedback(selectedTx.tx_id, "FALSE_POSITIVE")}
                        className="inline-flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/25"
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" /> False Positive
                      </button>
                    </div>
                  </div>

                  <div className="space-y-1.5 rounded-lg bg-slate-950/80 p-3 text-xs">
                    <div className="font-semibold text-slate-300">Top 3 Risk Reason Codes:</div>
                    {selectedTx.top_3_reason_codes.map((rc, idx) => (
                      <div key={idx} className="font-mono text-slate-400">
                        {idx + 1}. {rc}
                      </div>
                    ))}
                  </div>

                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={selectedTx.shap_waterfall}
                        layout="vertical"
                        margin={{ left: 40, right: 20 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                        <YAxis
                          type="category"
                          dataKey="feature"
                          stroke="#cbd5e1"
                          fontSize={11}
                          width={130}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0f172a",
                            borderColor: "#334155",
                            fontSize: 12,
                          }}
                        />
                        <Bar dataKey="shap_contribution" radius={[4, 4, 4, 4]}>
                          {selectedTx.shap_waterfall.map((entry, idx) => (
                            <Cell
                              key={idx}
                              fill={entry.shap_contribution >= 0 ? "#ef4444" : "#10b981"}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ) : (
                <div className="flex h-80 items-center justify-center text-xs text-slate-500">
                  Select a transaction from the queue to inspect SHAP reason codes.
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="flex items-center gap-3">
                <Activity className="h-5 w-5 text-sky-400" />
                <div>
                  <h2 className="text-sm font-bold text-white">
                    Population Stability Index (PSI) Feature Drift Monitor
                  </h2>
                  <p className="text-xs text-slate-400">
                    Sample size: {drift?.sample_size ?? 0} live events · Thresholds: WARN &ge; 0.10,
                    ALERT &ge; 0.25
                  </p>
                </div>
              </div>
              <span className="rounded-full bg-emerald-500/20 px-3 py-1 font-mono text-xs font-bold text-emerald-300">
                {drift?.overall_status ?? "OK"}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {(drift?.features ?? []).map((f) => (
                <div
                  key={f.feature}
                  className="rounded-xl border border-slate-800 bg-slate-900/70 p-4"
                >
                  <div className="mb-2 flex items-center justify-between text-xs">
                    <span className="font-semibold text-white">{f.label}</span>
                    <span className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-2 py-0.5 font-mono text-[11px] font-bold text-emerald-300">
                      {f.status === "DRIFT_ALERT" && <ShieldAlert className="h-3 w-3" />}
                      PSI: {f.psi.toFixed(4)}
                    </span>
                  </div>
                  <div className="h-44 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={f.histogram}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="bin" stroke="#94a3b8" fontSize={10} />
                        <YAxis stroke="#94a3b8" fontSize={10} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0f172a",
                            borderColor: "#334155",
                            fontSize: 11,
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Bar dataKey="train_pct" name="Train %" fill="#38bdf8" />
                        <Bar dataKey="live_pct" name="Live %" fill="#f59e0b" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
