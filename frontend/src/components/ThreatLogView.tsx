import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Crosshair,
  Download,
  RefreshCw,
  Search,
  ShieldAlert,
} from "lucide-react";
import { api } from "../api/client";
import type { AlertRecord } from "../types/skyshield";
import {
  formatAttackFamily,
  formatUtcTime,
  riskColor,
  severityStyle,
} from "../utils/aviation";
import { ProvenanceBadge } from "./ProvenanceBadge";

interface ThreatLogViewProps {
  onInspectAlert: (icao24: string, sessionId: string, alertId: number) => void;
}

export const ThreatLogView: React.FC<ThreatLogViewProps> = ({ onInspectAlert }) => {
  const [alerts, setAlerts] = useState<AlertRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [searchIcao, setSearchIcao] = useState("");
  const [severityFilter, setSeverityFilter] = useState("");
  const [attackFilter, setAttackFilter] = useState("");
  const [sourceFilter, setSourceFilter] = useState("");

  const fetchAlerts = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getAlerts({
        severity: severityFilter || undefined,
        attack_type: attackFilter || undefined,
        data_source: sourceFilter || undefined,
        limit: 500,
      });
      setAlerts(res.items);
      setTotal(res.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch alerts");
    } finally {
      setLoading(false);
    }
  }, [severityFilter, attackFilter, sourceFilter]);

  useEffect(() => {
    fetchAlerts();
  }, [fetchAlerts]);

  const filtered = useMemo(() => {
    const q = searchIcao.trim().toLowerCase();
    if (!q) return alerts;
    return alerts.filter(
      (a) =>
        a.icao24.toLowerCase().includes(q) ||
        a.session_id.toLowerCase().includes(q) ||
        (a.attack_type ?? "").toLowerCase().includes(q)
    );
  }, [alerts, searchIcao]);

  const exportCsv = () => {
    const headers = [
      "id",
      "session_id",
      "icao24",
      "timestamp",
      "severity",
      "risk_score",
      "confidence",
      "attack_type",
      "data_source",
      "physics_violations",
    ];
    const rows = filtered.map((a) => [
      a.id,
      a.session_id,
      a.icao24,
      a.timestamp,
      a.severity,
      (a.risk_score ?? 0).toFixed(2),
      (a.confidence ?? 0).toFixed(3),
      a.attack_type || "benign",
      a.data_source,
      `"${(a.physics_violations ?? []).join(";")}"`,
    ]);
    const csv = [headers.join(","), ...rows.map((r) => r.join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `skyshield_alerts_${new Date().toISOString().slice(0, 19).replace(/:/g, "-")}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex-1 overflow-y-auto bg-[#060A13] p-6">
      <div className="mx-auto max-w-7xl space-y-4">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="flex items-center gap-2 text-lg font-semibold text-slate-100">
              <ShieldAlert className="h-5 w-5 text-red-400" />
              Threat &amp; Alert Triage Log
            </h1>
            <p className="mt-0.5 font-mono text-xs text-slate-400">
              Persisted multi-layer fusion alerts · {filtered.length} shown of {total} total
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={fetchAlerts}
              className="flex items-center gap-1.5 rounded border border-slate-700 bg-slate-900 px-3 py-1.5 font-mono text-xs text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-300"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              REFRESH
            </button>
            <button
              onClick={exportCsv}
              disabled={filtered.length === 0}
              className="flex items-center gap-1.5 rounded border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 font-mono text-xs font-medium text-cyan-300 transition hover:bg-cyan-500/25 disabled:opacity-40"
            >
              <Download className="h-3.5 w-3.5" />
              EXPORT CSV
            </button>
          </div>
        </div>

        {/* Filter Bar */}
        <div className="grid grid-cols-1 gap-3 rounded-lg border border-slate-800/80 bg-slate-950/80 p-3.5 backdrop-blur-md sm:grid-cols-4">
          <div className="relative">
            <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={searchIcao}
              onChange={(e) => setSearchIcao(e.target.value)}
              placeholder="Search ICAO24 / session..."
              className="w-full rounded border border-slate-800 bg-slate-900/90 py-1.5 pl-8 pr-3 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
            />
          </div>

          <select
            value={severityFilter}
            onChange={(e) => setSeverityFilter(e.target.value)}
            className="rounded border border-slate-800 bg-slate-900/90 px-3 py-1.5 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
          >
            <option value="">All Severities</option>
            <option value="critical">Critical</option>
            <option value="high">High</option>
            <option value="medium">Medium</option>
            <option value="low">Low</option>
          </select>

          <select
            value={attackFilter}
            onChange={(e) => setAttackFilter(e.target.value)}
            className="rounded border border-slate-800 bg-slate-900/90 px-3 py-1.5 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
          >
            <option value="">All Attack Families</option>
            <option value="ghost">Ghost Aircraft</option>
            <option value="drift">Gradual Drift</option>
            <option value="replay">Replay</option>
            <option value="icao_spoofing">ICAO Spoofing</option>
            <option value="pgd">PGD Adversarial</option>
          </select>

          <select
            value={sourceFilter}
            onChange={(e) => setSourceFilter(e.target.value)}
            className="rounded border border-slate-800 bg-slate-900/90 px-3 py-1.5 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
          >
            <option value="">All Provenance Tags</option>
            <option value="real_recorded">Real Recorded</option>
            <option value="simulated_clean">Simulated Clean</option>
            <option value="simulated_attack">Simulated Attack</option>
            <option value="adversarial_perturbed">Adversarial Perturbed</option>
          </select>
        </div>

        {error && (
          <div className="rounded border border-red-500/40 bg-red-500/10 p-3 font-mono text-xs text-red-300">
            {error}
          </div>
        )}

        {/* Table */}
        <div className="overflow-hidden rounded-lg border border-slate-800/80 bg-slate-950/80 backdrop-blur-md">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-slate-800 bg-slate-900/70 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  <th className="px-4 py-3">Timestamp (UTC)</th>
                  <th className="px-4 py-3">ICAO24</th>
                  <th className="px-4 py-3">Severity</th>
                  <th className="px-4 py-3">Risk</th>
                  <th className="px-4 py-3">Attack Family</th>
                  <th className="px-4 py-3">Provenance</th>
                  <th className="px-4 py-3">Physics Violations</th>
                  <th className="px-4 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono text-xs">
                {filtered.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="px-4 py-12 text-center text-slate-500">
                      {loading ? "Loading alerts..." : "No persisted alerts match current filters."}
                    </td>
                  </tr>
                ) : (
                  filtered.map((a) => {
                    const sev = severityStyle(a.severity);
                    return (
                      <tr
                        key={a.id}
                        className="transition hover:bg-slate-900/60"
                      >
                        <td className="px-4 py-2.5 text-slate-400 tabular-nums">
                          {formatUtcTime(a.timestamp)}
                        </td>
                        <td className="px-4 py-2.5 font-bold text-slate-100 uppercase">
                          {a.icao24}
                        </td>
                        <td className="px-4 py-2.5">
                          <span
                            className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase ${sev.bg} ${sev.text} ${sev.border}`}
                          >
                            {sev.label}
                          </span>
                        </td>
                        <td
                          className="px-4 py-2.5 font-bold tabular-nums"
                          style={{ color: riskColor(a.risk_score ?? 0) }}
                        >
                          {(a.risk_score ?? 0).toFixed(1)}
                        </td>
                        <td className="px-4 py-2.5 text-cyan-300">
                          {formatAttackFamily(a.attack_type)}
                        </td>
                        <td className="px-4 py-2.5">
                          <ProvenanceBadge source={a.data_source} compact />
                        </td>
                        <td className="px-4 py-2.5 text-slate-400">
                          {a.physics_violations?.length > 0
                            ? a.physics_violations.join(", ")
                            : "—"}
                        </td>
                        <td className="px-4 py-2.5 text-right">
                          <button
                            onClick={() => onInspectAlert(a.icao24, a.session_id, a.id)}
                            className="inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-[11px] text-cyan-300 transition hover:bg-cyan-500/20"
                          >
                            <Crosshair className="h-3 w-3" /> SHAP Inspect
                          </button>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
