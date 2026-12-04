import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Compass,
  Cpu,
  Gauge,
  Lock,
  Navigation,
  ShieldAlert,
  Unlock,
  X,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import type { InspectorResponse, LiveAircraft, ShapDriver } from "../types/skyshield";
import {
  formatAttackFamily,
  formatFlightLevel,
  formatHeading,
  formatKnots,
  formatUtcTime,
  riskColor,
  severityStyle,
} from "../utils/aviation";
import { ProvenanceBadge } from "./ProvenanceBadge";

interface InspectorDrawerProps {
  icao24: string | null;
  sessionId: string | null;
  alertId?: number | null;
  liveAircraft?: LiveAircraft;
  followSelected: boolean;
  onToggleFollow: () => void;
  onClose: () => void;
}

export const InspectorDrawer: React.FC<InspectorDrawerProps> = ({
  icao24,
  sessionId,
  alertId,
  liveAircraft,
  followSelected,
  onToggleFollow,
  onClose,
}) => {
  const [data, setData] = useState<InspectorResponse | null>(null);
  const [explainDrivers, setExplainDrivers] = useState<ShapDriver[] | null>(null);
  const [crossResidual, setCrossResidual] = useState<{ score: number; interpretation: string; unit: string } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!icao24) {
      setData(null);
      setExplainDrivers(null);
      setCrossResidual(null);
      return;
    }

    let cancelled = false;
    setLoading((prev) => (data?.icao24 === icao24 ? prev : true));
    setError(null);

    (async () => {
      try {
        const res = await api.getInspector(icao24, sessionId, alertId);
        if (cancelled) return;
        setData(res);

        const targetAlertId = alertId ?? res.alert?.id;
        if (targetAlertId != null) {
          try {
            const exp = await api.explainAlert(targetAlertId);
            if (!cancelled && Array.isArray(exp.shap_drivers)) {
              setExplainDrivers(exp.shap_drivers);
            }
            if (!cancelled && exp.cross_source_residual) {
              setCrossResidual(exp.cross_source_residual);
            }
          } catch {
            // Fall back to inspector's embedded shap_drivers
          }
        } else {
          setExplainDrivers(null);
          setCrossResidual(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load track inspector");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [icao24, sessionId, alertId, liveAircraft?.timestamp]);

  const timelineData = useMemo(() => {
    if (!data?.timeline) return [];
    return data.timeline.slice(-120).map((pt) => ({
      time: formatUtcTime(pt.timestamp).replace("Z", ""),
      altitude:
        pt.altitude != null && Number.isFinite(pt.altitude)
          ? Math.round(pt.altitude)
          : null,
      speed:
        pt.velocity != null && Number.isFinite(pt.velocity)
          ? Math.round(pt.velocity * 1.94384)
          : null,
      risk:
        pt.risk_score != null && Number.isFinite(pt.risk_score)
          ? Number(pt.risk_score.toFixed(1))
          : 0,
    }));
  }, [data]);

  const shapData = useMemo(() => {
    const raw = explainDrivers ?? data?.shap_drivers ?? [];
    return raw
      .filter((d) => d && typeof d.value === "number" && Number.isFinite(d.value))
      .slice(0, 5)
      .map((d) => ({
        name: d.description || d.feature || "feature",
        value: Number(d.value.toFixed(3)),
      }))
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  }, [explainDrivers, data]);

  const cleanViolations = useMemo(() => {
    return (data?.physics_violations ?? [])
      .map((r) => r.trim())
      .filter((r) => r.length > 0 && r !== "[]");
  }, [data]);

  if (!icao24) return null;

  const latestPoint = data?.timeline?.[data.timeline.length - 1];
  const currentRisk = Number.isFinite(data?.risk_score)
    ? (data?.risk_score ?? 0)
    : (liveAircraft?.risk_score ?? 0);
  const currentConf = Number.isFinite(data?.confidence)
    ? (data?.confidence ?? 0)
    : (liveAircraft?.confidence ?? 0);
  const currentSeverity = data?.severity ?? liveAircraft?.severity ?? "normal";
  const currentSource = data?.data_source ?? liveAircraft?.data_source ?? "simulated_clean";
  const currentAttack = data?.attack_type || liveAircraft?.attack_type || "";
  const lat = latestPoint?.latitude ?? liveAircraft?.latitude;
  const lon = latestPoint?.longitude ?? liveAircraft?.longitude;
  const alt = latestPoint?.altitude ?? liveAircraft?.altitude;
  const vel = latestPoint?.velocity ?? liveAircraft?.velocity;
  const hdg = latestPoint?.heading ?? liveAircraft?.heading;
  const vrate = latestPoint?.vertical_rate ?? liveAircraft?.vertical_rate;

  const sev = severityStyle(currentSeverity);
  const ringColor = riskColor(currentRisk);
  const radius = 38;
  const circumference = 2 * Math.PI * radius;
  const clampedRisk = Math.min(100, Math.max(0, currentRisk));
  const strokeDashoffset = circumference - (clampedRisk / 100) * circumference;

  const clampPct = (v: number | undefined | null) =>
    v != null && Number.isFinite(v) ? Math.min(100, Math.max(0, Math.round(v * 100))) : 0;

  const mlPct = clampPct(data?.fusion?.ml_anomaly);
  const physPct = clampPct(data?.fusion?.physics);
  const crossPct = clampPct(crossResidual?.score ?? data?.fusion?.cross_source);

  return (
    <aside className="fixed right-0 top-12 bottom-0 z-50 flex w-full max-w-[460px] flex-col border-l border-cyan-500/20 bg-[#050A14]/95 shadow-2xl backdrop-blur-xl">
      {/* Header */}
      <div className="flex items-start justify-between border-b border-slate-800/80 px-5 py-3.5">
        <div>
          <div className="flex items-center gap-2.5">
            <span className="font-mono text-lg font-bold tracking-wider text-slate-100 uppercase">
              {icao24}
            </span>
            <ProvenanceBadge source={currentSource} compact />
            <span
              className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${sev.bg} ${sev.text} ${sev.border}`}
            >
              {sev.label}
            </span>
          </div>
          <div className="mt-1 flex items-center gap-2 font-mono text-[11px] text-slate-400">
            <span className="text-cyan-400">{formatAttackFamily(currentAttack)}</span>
            {data?.family_confidence != null && data.family_confidence > 0 && (
              <span className="text-slate-500 tabular-nums">
                ({Math.round(data.family_confidence * 100)}% conf)
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={onToggleFollow}
            title="Lock radar camera onto selected aircraft"
            className={`flex items-center gap-1.5 rounded border px-2.5 py-1.5 font-mono text-[11px] font-medium transition ${
              followSelected
                ? "border-cyan-500/60 bg-cyan-500/20 text-cyan-200 shadow-[0_0_12px_rgba(6,182,212,0.25)]"
                : "border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200"
            }`}
          >
            {followSelected ? (
              <Lock className="h-3.5 w-3.5 text-cyan-300" />
            ) : (
              <Unlock className="h-3.5 w-3.5" />
            )}
            {followSelected ? "FOLLOWING" : "FOLLOW"}
          </button>

          <button
            onClick={onClose}
            className="rounded border border-slate-800 bg-slate-900/70 p-1.5 text-slate-400 transition hover:border-slate-700 hover:text-slate-100"
            aria-label="Close inspector"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
        {loading && !data && (
          <div className="rounded border border-slate-800 bg-slate-900/50 p-4 font-mono text-xs text-cyan-400">
            Querying track telemetry &amp; SHAP explainer...
          </div>
        )}
        {error && (
          <div className="rounded border border-red-500/40 bg-red-500/10 p-3 font-mono text-xs text-red-300">
            {error}
          </div>
        )}

        {/* Telemetry Grid */}
        <div className="grid grid-cols-3 gap-2">
          <div className="rounded border border-slate-800/80 bg-slate-900/50 p-2.5">
            <div className="flex items-center gap-1 text-[10px] font-medium uppercase tracking-wider text-slate-500">
              <Navigation className="h-3 w-3 text-cyan-400" /> Position
            </div>
            <div className="mt-1 font-mono text-xs text-slate-200 tabular-nums">
              {lat != null ? lat.toFixed(3) : "--"}, {lon != null ? lon.toFixed(3) : "--"}
            </div>
          </div>
          <div className="rounded border border-slate-800/80 bg-slate-900/50 p-2.5">
            <div className="flex items-center gap-1 text-[10px] font-medium uppercase tracking-wider text-slate-500">
              <Gauge className="h-3 w-3 text-cyan-400" /> Alt / Spd
            </div>
            <div className="mt-1 font-mono text-xs text-slate-200 tabular-nums">
              {formatFlightLevel(alt)} · {formatKnots(vel)}
            </div>
          </div>
          <div className="rounded border border-slate-800/80 bg-slate-900/50 p-2.5">
            <div className="flex items-center gap-1 text-[10px] font-medium uppercase tracking-wider text-slate-500">
              <Compass className="h-3 w-3 text-cyan-400" /> Hdg / VRate
            </div>
            <div className="mt-1 font-mono text-xs text-slate-200 tabular-nums">
              {formatHeading(hdg)} ·{" "}
              {vrate != null ? `${vrate >= 0 ? "+" : ""}${vrate.toFixed(1)} m/s` : "--"}
            </div>
          </div>
        </div>

        {/* Risk Gauge + Fusion Breakdown */}
        <div className="flex items-center gap-4 rounded-lg border border-slate-800/80 bg-slate-900/50 p-4">
          <div className="relative flex h-24 w-24 shrink-0 items-center justify-center">
            <svg className="h-24 w-24 -rotate-90" viewBox="0 0 96 96">
              <circle
                cx="48"
                cy="48"
                r={radius}
                stroke="rgba(30,41,59,0.9)"
                strokeWidth="7"
                fill="transparent"
              />
              <circle
                cx="48"
                cy="48"
                r={radius}
                stroke={ringColor}
                strokeWidth="7"
                strokeDasharray={circumference}
                strokeDashoffset={strokeDashoffset}
                strokeLinecap="round"
                fill="transparent"
                className="transition-all duration-500"
              />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <span
                className="font-mono text-xl font-bold tabular-nums"
                style={{ color: ringColor }}
              >
                {Math.round(currentRisk)}
              </span>
              <span className="font-mono text-[9px] tracking-widest text-slate-500">
                RISK
              </span>
            </div>
          </div>

          <div className="flex-1 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">Fusion Evidence</span>
              <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                Conf: {Math.round(currentConf * 100)}%
              </span>
            </div>

            <div className="space-y-1.5">
              <div>
                <div className="flex justify-between font-mono text-[10px] text-slate-400">
                  <span>ML Detector</span>
                  <span className="tabular-nums text-cyan-300">{mlPct}%</span>
                </div>
                <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-cyan-400 transition-all duration-300"
                    style={{ width: `${mlPct}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex justify-between font-mono text-[10px] text-slate-400">
                  <span>Physics Engine</span>
                  <span className="tabular-nums text-amber-300">{physPct}%</span>
                </div>
                <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-amber-400 transition-all duration-300"
                    style={{ width: `${physPct}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex justify-between font-mono text-[10px] text-slate-400">
                  <span>Cross-Source / GNSS</span>
                  <span className="tabular-nums text-emerald-300">{crossPct}%</span>
                </div>
                <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-emerald-400 transition-all duration-300"
                    style={{ width: `${crossPct}%` }}
                  />
                </div>
                {crossResidual && (
                  <div className="mt-1 font-mono text-[10px] text-slate-500">
                    {crossResidual.interpretation}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Physics Rule Violations */}
        <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
              Physics Rule Violations
            </h3>
            <span className="font-mono text-[10px] text-slate-500 tabular-nums">
              {cleanViolations.length} triggered
            </span>
          </div>
          {cleanViolations.length > 0 ? (
            <div className="flex flex-wrap gap-1.5">
              {cleanViolations.map((rule) => (
                <span
                  key={rule}
                  className="inline-flex items-center gap-1 rounded border border-red-500/40 bg-red-500/15 px-2 py-1 font-mono text-[11px] font-medium text-red-300 shadow-[0_0_10px_rgba(239,68,68,0.12)]"
                >
                  <ShieldAlert className="h-3 w-3 text-red-400" />
                  {rule.replace(/_/g, " ")}
                </span>
              ))}
            </div>
          ) : (
            <div className="font-mono text-xs text-emerald-400/80">
              All kinematic &amp; envelope checks nominal.
            </div>
          )}
        </div>

        {/* Telemetry Timeline */}
        <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3.5">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
            Telemetry &amp; Risk Timeline
          </h3>
          {timelineData.length > 0 ? (
            <div className="h-44 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={timelineData} margin={{ top: 5, right: 8, left: -18, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.7)" />
                  <XAxis
                    dataKey="time"
                    tick={{ fill: "#64748b", fontSize: 10, fontFamily: "JetBrains Mono" }}
                    minTickGap={24}
                  />
                  <YAxis
                    yAxisId="risk"
                    domain={[0, 100]}
                    tick={{ fill: "#94a3b8", fontSize: 10, fontFamily: "JetBrains Mono" }}
                  />
                  <YAxis yAxisId="alt" orientation="right" hide />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "rgba(2,6,23,0.95)",
                      borderColor: "rgba(51,65,85,0.9)",
                      fontSize: "11px",
                      fontFamily: "JetBrains Mono",
                    }}
                  />
                  <Line
                    yAxisId="risk"
                    type="monotone"
                    dataKey="risk"
                    name="Risk (0-100)"
                    stroke="#EF4444"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    yAxisId="alt"
                    type="monotone"
                    dataKey="speed"
                    name="Speed (KT)"
                    stroke="#06B6D4"
                    strokeWidth={1.5}
                    dot={false}
                    connectNulls
                    isAnimationActive={false}
                  />
                  <Line
                    yAxisId="alt"
                    type="monotone"
                    dataKey="altitude"
                    name="Alt (m)"
                    stroke="#10B981"
                    strokeWidth={1.2}
                    strokeDasharray="3 3"
                    dot={false}
                    connectNulls
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="py-6 text-center font-mono text-xs text-slate-500">
              Awaiting track window telemetry...
            </div>
          )}
        </div>

        {/* SHAP Feature Attribution */}
        <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
              <Cpu className="h-3.5 w-3.5 text-cyan-400" />
              Top-5 SHAP Feature Attribution
            </h3>
          </div>
          {shapData.length > 0 ? (
            <div className="h-44 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={shapData}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 4, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,41,59,0.6)" />
                  <XAxis
                    type="number"
                    tick={{ fill: "#64748b", fontSize: 10, fontFamily: "JetBrains Mono" }}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={145}
                    tick={{ fill: "#cbd5e1", fontSize: 10, fontFamily: "JetBrains Mono" }}
                  />
                  <ReferenceLine x={0} stroke="#475569" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "rgba(2,6,23,0.95)",
                      borderColor: "rgba(51,65,85,0.9)",
                      fontSize: "11px",
                      fontFamily: "JetBrains Mono",
                    }}
                  />
                  <Bar dataKey="value" name="SHAP impact" radius={[0, 3, 3, 0]} isAnimationActive={false}>
                    {shapData.map((entry, idx) => (
                      <Cell
                        key={`cell-${idx}`}
                        fill={entry.value >= 0 ? "#EF4444" : "#10B981"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="py-6 text-center font-mono text-xs text-slate-500">
              No alert triggered on this track yet (SHAP runs on flagged windows).
            </div>
          )}
        </div>
      </div>
    </aside>
  );
};
