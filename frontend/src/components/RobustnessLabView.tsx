import React, { useEffect, useMemo, useState } from "react";
import {
  Cpu,
  FlaskConical,
  RefreshCw,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import type { AggregateMetric, ExperimentMetricsResponse } from "../types/skyshield";

function meanOf(node: unknown, key?: string): number {
  let target = node as Record<string, unknown> | AggregateMetric | number | undefined;
  if (key && target && typeof target === "object") {
    target = (target as Record<string, unknown>)[key] as typeof target;
  }
  if (target && typeof target === "object" && "mean" in target) {
    const m = (target as AggregateMetric).mean;
    return m != null ? Number(m) : NaN;
  }
  if (typeof target === "number") return target;
  return NaN;
}

function toPct(val: number, decimals = 1): number | null {
  return Number.isFinite(val) ? Number((val * 100).toFixed(decimals)) : null;
}

function toNum(val: number, decimals = 1): number | null {
  return Number.isFinite(val) ? Number(val.toFixed(decimals)) : null;
}

function pctStr(val: number): string {
  return Number.isFinite(val) ? `${(val * 100).toFixed(1)}%` : "N/A";
}

export const RobustnessLabView: React.FC = () => {
  const [res, setRes] = useState<ExperimentMetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadMetrics = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getExperimentMetrics();
      setRes(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load experiment metrics");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadMetrics();
  }, []);

  const exp = res?.export?.experiments;

  // E1: Baseline vs Deep Model
  const e1Data = useMemo(() => {
    const e1 = exp?.E1;
    if (!e1) return [];
    const detectors = [
      ["random_forest", "Random Forest"],
      ["xgboost", "XGBoost"],
      ["lightgbm", "LightGBM"],
      ["lstm_classifier", "LSTM Classifier"],
      ["lstm_autoencoder", "LSTM Autoencoder"],
    ] as const;
    return detectors
      .map(([k, label]) => ({
        model: label,
        precision: toPct(meanOf(e1[k], "precision")),
        recall: toPct(meanOf(e1[k], "recall")),
        macro_f1: toPct(meanOf(e1[k], "macro_f1")),
        roc_auc: toPct(meanOf(e1[k], "roc_auc")),
        pr_auc: toPct(meanOf(e1[k], "pr_auc")),
      }))
      .filter((d) => d.roc_auc !== null || d.recall !== null);
  }, [exp]);

  // E2: Support-weighted Per-Attack-Type Recall across seeds
  const e2Data = useMemo(() => {
    const e2 = exp?.E2;
    if (!e2) return [];
    const families = [
      ["1", "Ghost"],
      ["2", "Drift"],
      ["3", "Replay"],
      ["4", "ICAO Spoof"],
    ] as const;

    const extractWeightedRecall = (modelKey: string, classId: string): number | null => {
      const node = e2[modelKey] as Record<string, unknown> | undefined;
      if (!node) return null;
      const pcr = node["per_class_recall"] as
        | Record<string, AggregateMetric>
        | Array<Record<string, number>>
        | undefined;
      const pcs = node["per_class_support"] as
        | Record<string, AggregateMetric>
        | Array<Record<string, number>>
        | undefined;
      if (!pcr) return null;

      if (!Array.isArray(pcr) && typeof pcr === "object") {
        return toPct(meanOf(pcr[classId]));
      }

      if (Array.isArray(pcr)) {
        let weightedSum = 0;
        let supportSum = 0;
        let plainSum = 0;
        let plainCount = 0;

        pcr.forEach((row, idx) => {
          const r = row?.[classId];
          if (typeof r !== "number" || !Number.isFinite(r)) return;
          const supRow = Array.isArray(pcs) ? pcs[idx] : undefined;
          const sup = supRow?.[classId];
          if (typeof sup === "number" && sup > 0) {
            weightedSum += r * sup;
            supportSum += sup;
          } else {
            plainSum += r;
            plainCount += 1;
          }
        });

        if (supportSum > 0) return toPct(weightedSum / supportSum);
        if (plainCount > 0) return toPct(plainSum / plainCount);
      }
      return null;
    };

    return families.map(([id, name]) => ({
      family: name,
      random_forest: extractWeightedRecall("random_forest", id),
      xgboost: extractWeightedRecall("xgboost", id),
      lightgbm: extractWeightedRecall("lightgbm", id),
      lstm: extractWeightedRecall("lstm_classifier", id),
    }));
  }, [exp]);

  // E3 (RQ1): Adaptive Adversary Recall Drop + Temporal attacks
  const e3Data = useMemo(() => {
    const e3 = exp?.E3;
    if (!e3) return [];
    const epsSet = new Set<string>();
    Object.keys(e3).forEach((k) => {
      const m = k.match(/_eps(.+)$/);
      if (m) epsSet.add(m[1]);
    });
    return Array.from(epsSet)
      .sort((a, b) => Number(a) - Number(b))
      .map((eps) => ({
        eps: `ε=${eps}`,
        clean: toPct(meanOf(e3[`pgd_eps${eps}`] ?? e3[`fgsm_eps${eps}`], "clean_recall")),
        fgsm: toPct(meanOf(e3[`fgsm_eps${eps}`], "attacked_recall")),
        pgd: toPct(meanOf(e3[`pgd_eps${eps}`], "attacked_recall")),
      }));
  }, [exp]);

  const e3Temporal = useMemo(() => {
    const e3 = exp?.E3;
    if (!e3) return [];
    return ["temporal_shift", "time_warp"]
      .filter((k) => e3[k])
      .map((k) => ({
        name: k.replace("_", " ").toUpperCase(),
        clean: pctStr(meanOf(e3[k], "clean_recall")),
        attacked: pctStr(meanOf(e3[k], "attacked_recall")),
        asr: pctStr(meanOf(e3[k], "attack_success_rate")),
      }));
  }, [exp]);

  // E4 (RQ2): Physics Layer Ablation
  const e4Data = useMemo(() => {
    const e4 = exp?.E4;
    if (!e4) return [];
    return [
      ["ml_only", "ML Only"],
      ["fusion_without_physics", "Fusion w/o Physics"],
      ["fusion_with_physics", "Fusion + Physics"],
    ].map(([k, label]) => ({
      variant: label,
      recall: toPct(meanOf(e4[k], "detection_recall")),
      far: toPct(meanOf(e4[k], "false_alarm_rate"), 2),
    }));
  }, [exp]);

  // E5 (RQ3): Adversarial Training Trade-off
  const e5Data = useMemo(() => {
    const e5 = exp?.E5;
    if (!e5) return [];
    return [
      ["standard", "Standard LSTM"],
      ["hardened", "Adversarially Trained"],
    ].map(([k, label]) => ({
      model: label,
      clean: toPct(meanOf(e5[k], "clean_accuracy")),
      robust: toPct(meanOf(e5[k], "robust_accuracy")),
    }));
  }, [exp]);

  // E6 (RQ4): Cross-Region / Cross-Time
  const e6Data = useMemo(() => {
    const e6 = exp?.E6;
    if (!e6) return [];
    return [
      ["in_domain", "In-Domain"],
      ["cross_region", "Unseen Regions"],
      ["cross_time", "Unseen Days"],
    ].map(([k, label]) => ({
      split: label,
      f1: toPct(meanOf(e6[k], "f1")),
      pr_auc: toPct(meanOf(e6[k], "pr_auc")),
    }));
  }, [exp]);

  // E7 (RQ5): Poisoning vs Sanitization
  const e7Data = useMemo(() => {
    const e7 = exp?.E7;
    if (!e7) return [];
    return Object.keys(e7)
      .sort((a, b) => Number(a.replace("rate", "")) - Number(b.replace("rate", "")))
      .map((k) => {
        const entry = e7[k];
        const rate = meanOf(entry?.poisoned, "actual_poison_rate");
        const fallbackRate = Number(k.replace("rate", ""));
        const displayRate = Number.isFinite(rate) ? rate : fallbackRate;
        return {
          rate: `${(displayRate * 100).toFixed(1)}%`,
          poisoned: toPct(meanOf(entry?.poisoned, "detection_rate")),
          sanitized: toPct(meanOf(entry?.sanitized, "detection_rate")),
          baseline: toPct(meanOf(entry?.clean_baseline)),
        };
      });
  }, [exp]);

  // E8: Latency per seed
  const e8Data = useMemo(() => {
    const seeds = exp?.E8?.per_update_latency_ms?.per_seed ?? [];
    return seeds
      .filter((ms): ms is number => typeof ms === "number" && Number.isFinite(ms))
      .map((ms, idx) => ({
        seed: `Seed ${idx + 1}`,
        latency_ms: toNum(ms),
      }));
  }, [exp]);

  const meanLatency = meanOf(exp?.E8?.per_update_latency_ms);
  const throughput = meanOf(exp?.E8?.throughput_tracks_per_s);
  const peakRam = meanOf(exp?.E8?.peak_ram_mb);
  const budgetMs = meanOf(exp?.E8?.budget_ms) || 1000;
  const shapAgreement = meanOf(exp?.E9?.shap_attack_mechanic_agreement);

  const tooltipStyle = {
    backgroundColor: "rgba(2,6,23,0.95)",
    borderColor: "rgba(51,65,85,0.9)",
    fontSize: "11px",
    fontFamily: "JetBrains Mono",
  };

  return (
    <div className="flex-1 overflow-y-auto bg-[#040810] p-6">
      <div className="mx-auto max-w-7xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="flex items-center gap-2 font-display text-lg font-bold tracking-wider uppercase text-slate-100">
              <FlaskConical className="h-5 w-5 text-cyan-400" />
              Adversarial Robustness Lab (Experiments E1–E9)
            </h1>
            <p className="mt-0.5 font-mono text-xs text-slate-400">
              {res?.export?.generated_utc
                ? `Exported ${res.export.generated_utc} · Seeds: ${res.export.seeds.join(", ")}`
                : "Evaluation suite covering RQ1–RQ5, latency budget, and SHAP sanity"}
            </p>
          </div>
          <button
            onClick={loadMetrics}
            className="flex items-center gap-1.5 rounded border border-slate-700 bg-slate-900 px-3 py-1.5 font-mono text-xs text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-300"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            RELOAD EXPORT
          </button>
        </div>

        {error && (
          <div className="rounded border border-red-500/40 bg-red-500/10 p-4 font-mono text-xs text-red-300">
            {error}
          </div>
        )}

        {!loading && res && !res.available && (
          <div className="rounded-lg border border-amber-500/40 bg-slate-950/80 p-6">
            <div className="flex items-center gap-2 font-mono text-sm font-semibold text-amber-300">
              <Terminal className="h-4 w-4" />
              Experiment Metrics Not Yet Generated
            </div>
            <p className="mt-2 text-xs text-slate-300">
              {res.detail || "Run the offline experiment harness to populate E1–E9 charts:"}
            </p>
            <pre className="mt-3 rounded border border-slate-800 bg-slate-900 p-3 font-mono text-xs text-cyan-300">
              python -m scripts.run_experiments
            </pre>
          </div>
        )}

        {res?.available && exp && (
          <>
            {/* Headline KPI Tiles */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-3.5">
                <div className="font-mono text-[10px] uppercase text-slate-400">
                  E4 · Fusion+Physics Recall
                </div>
                <div className="mt-1 font-mono text-xl font-bold text-emerald-400 tabular-nums">
                  {pctStr(meanOf(exp.E4?.["fusion_with_physics"], "detection_recall"))}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-3.5">
                <div className="font-mono text-[10px] uppercase text-slate-400">
                  E5 · Hardened Robust Acc
                </div>
                <div className="mt-1 font-mono text-xl font-bold text-cyan-400 tabular-nums">
                  {pctStr(meanOf(exp.E5?.["hardened"], "robust_accuracy"))}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-3.5">
                <div className="font-mono text-[10px] uppercase text-slate-400">
                  E6 · Cross-Region F1
                </div>
                <div className="mt-1 font-mono text-xl font-bold text-amber-400 tabular-nums">
                  {pctStr(meanOf(exp.E6?.["cross_region"], "f1"))}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-3.5">
                <div className="font-mono text-[10px] uppercase text-slate-400">
                  E8 · Mean CPU Latency
                </div>
                <div className="mt-1 font-mono text-xl font-bold text-cyan-300 tabular-nums">
                  {Number.isFinite(meanLatency) ? `${meanLatency.toFixed(0)} ms` : "N/A"}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-3.5">
                <div className="font-mono text-[10px] uppercase text-slate-400">
                  E9 · SHAP Agreement
                </div>
                <div className="mt-1 font-mono text-xl font-bold text-emerald-400 tabular-nums">
                  {pctStr(shapAgreement)}
                </div>
              </div>
            </div>

            {/* Chart Grid */}
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              {/* E1 */}
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-4">
                <h2 className="mb-3 font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                  E1 · Baseline vs. Deep Model Comparison (%)
                </h2>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={e1Data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.7)" />
                      <XAxis dataKey="model" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="precision" name="Precision %" fill="#06B6D4" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="recall" name="Recall %" fill="#10B981" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="roc_auc" name="ROC-AUC %" fill="#F59E0B" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="pr_auc" name="PR-AUC %" fill="#8B5CF6" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* E2 */}
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-4">
                <h2 className="mb-3 font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                  E2 · Support-Weighted Per-Attack-Type Recall (%)
                </h2>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={e2Data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.7)" />
                      <XAxis dataKey="family" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="random_forest" name="Random Forest %" fill="#10B981" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="xgboost" name="XGBoost %" fill="#06B6D4" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="lightgbm" name="LightGBM %" fill="#F59E0B" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="lstm" name="LSTM Classifier %" fill="#EF4444" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* E3 / RQ1 */}
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-4">
                <h2 className="mb-3 font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                  E3 (RQ1) · Clean vs. Adaptive Adversarial Recall (%)
                </h2>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={e3Data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.7)" />
                      <XAxis dataKey="eps" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Line type="monotone" dataKey="clean" name="Clean Recall %" stroke="#10B981" strokeDasharray="4 4" strokeWidth={2} connectNulls />
                      <Line type="monotone" dataKey="fgsm" name="FGSM Recall %" stroke="#F59E0B" strokeWidth={2} connectNulls />
                      <Line type="monotone" dataKey="pgd" name="PGD Recall %" stroke="#EF4444" strokeWidth={2} connectNulls />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                {e3Temporal.length > 0 && (
                  <div className="mt-2 grid grid-cols-2 gap-2 border-t border-slate-800/70 pt-2 font-mono text-[10px]">
                    {e3Temporal.map((t) => (
                      <div key={t.name} className="rounded bg-slate-900/70 px-2.5 py-1.5 text-slate-300">
                        <span className="text-cyan-400">{t.name}:</span>{" "}
                        {t.attacked} recall (ASR {t.asr})
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* E4 / RQ2 */}
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-4">
                <h2 className="mb-3 font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                  E4 (RQ2) · Physics-Layer Ablation Recovery (%)
                </h2>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={e4Data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.7)" />
                      <XAxis dataKey="variant" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="recall" name="Detection Recall %" fill="#10B981" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="far" name="False Alarm Rate %" fill="#EF4444" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                {(exp.E4 as Record<string, unknown> | undefined)?.significance != null && (
                  <div className="mt-2 rounded bg-slate-900/70 px-2.5 py-1.5 font-mono text-[10px] text-slate-300">
                    {(() => {
                      const sig = (exp.E4 as Record<string, Record<string, unknown>>).significance;
                      return `Wilcoxon p=${sig.p_value ?? "n/a"} (significant=${String(sig.significant)}) · ${sig.caveat ?? ""}`;
                    })()}
                  </div>
                )}
              </div>

              {/* E5 / RQ3 */}
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-4">
                <h2 className="mb-3 font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                  E5 (RQ3) · Adversarial Training Clean vs. Robust (%)
                </h2>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={e5Data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.7)" />
                      <XAxis dataKey="model" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="clean" name="Clean Accuracy %" fill="#10B981" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="robust" name="Robust Accuracy %" fill="#06B6D4" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                {(exp.E5 as Record<string, unknown> | undefined)?.significance != null && (
                  <div className="mt-2 rounded bg-slate-900/70 px-2.5 py-1.5 font-mono text-[10px] text-slate-300">
                    {(() => {
                      const sig = (exp.E5 as Record<string, Record<string, unknown>>).significance;
                      return `Wilcoxon p=${sig.p_value ?? "n/a"} (significant=${String(sig.significant)}) · ${sig.caveat ?? ""}`;
                    })()}
                  </div>
                )}
              </div>

              {/* E6 / RQ4 */}
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-4">
                <h2 className="mb-3 font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                  E6 (RQ4) · Cross-Region &amp; Cross-Time Generalization (%)
                </h2>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={e6Data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.7)" />
                      <XAxis dataKey="split" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="f1" name="F1 Score %" radius={[3, 3, 0, 0]}>
                        {e6Data.map((_, i) => (
                          <Cell
                            key={i}
                            fill={i === 0 ? "#10B981" : i === 1 ? "#F59E0B" : "#06B6D4"}
                          />
                        ))}
                      </Bar>
                      <Bar dataKey="pr_auc" name="PR-AUC %" fill="#64748B" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* E7 / RQ5 */}
              <div className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-4">
                <h2 className="mb-3 font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                  E7 (RQ5) · Poisoning Degradation vs. Sanitized Resilience (%)
                </h2>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={e7Data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.7)" />
                      <XAxis dataKey="rate" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Line type="monotone" dataKey="baseline" name="Clean Baseline %" stroke="#10B981" strokeDasharray="4 4" strokeWidth={2} connectNulls />
                      <Line type="monotone" dataKey="sanitized" name="Sanitized Retraining %" stroke="#06B6D4" strokeWidth={2} connectNulls />
                      <Line type="monotone" dataKey="poisoned" name="Poisoned Training %" stroke="#EF4444" strokeWidth={2} connectNulls />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* E8 & E9 */}
              <div className="flex flex-col justify-between rounded-lg border border-slate-800/80 bg-slate-950/80 p-4">
                <div>
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <h2 className="flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                      <Cpu className="h-3.5 w-3.5 text-cyan-400" />
                      E8 · CPU Inference Latency vs. &lt; {budgetMs} ms Target
                    </h2>
                    <span className="font-mono text-[10px] text-slate-400 tabular-nums">
                      {Number.isFinite(throughput) ? `${throughput.toFixed(1)} trk/s` : ""}{" "}
                      {Number.isFinite(peakRam) ? `· ${peakRam.toFixed(0)} MB RAM` : ""}
                    </span>
                  </div>
                  <div className="h-44 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={e8Data}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.7)" />
                        <XAxis dataKey="seed" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                        <YAxis domain={[0, Math.max(budgetMs, 1000)]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                        <Tooltip contentStyle={tooltipStyle} />
                        <ReferenceLine
                          y={budgetMs}
                          stroke="#EF4444"
                          strokeDasharray="4 4"
                          label={{ value: `${budgetMs} ms budget`, fill: "#EF4444", fontSize: 10 }}
                        />
                        <Bar dataKey="latency_ms" name="Latency (ms)" fill="#06B6D4" radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="mt-3 flex items-center justify-between rounded border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-emerald-400" />
                    <span className="font-mono text-xs text-slate-200">
                      E9 · SHAP Attack-Mechanic Agreement
                    </span>
                  </div>
                  <span className="font-mono text-sm font-bold text-emerald-400 tabular-nums">
                    {pctStr(shapAgreement)}
                  </span>
                </div>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
};
