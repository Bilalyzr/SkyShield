import React, { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import {
  Circle,
  LayerGroup,
  MapContainer,
  Marker,
  Polyline,
  TileLayer,
  useMap,
  useMapEvents,
} from "react-leaflet";
import "leaflet/dist/leaflet.css";
import {
  Activity,
  AlertOctagon,
  ChevronDown,
  ChevronUp,
  Crosshair,
  Eye,
  EyeOff,
  Gauge,
  Loader2,
  Pause,
  Play,
  Radar,
  Radio,
  RefreshCw,
  ShieldCheck,
  Square,
  WifiOff,
  Zap,
} from "lucide-react";
import { api } from "../api/client";
import type {
  AttackFamily,
  LiveAircraft,
  LiveAlert,
  ReplayStatus,
} from "../types/skyshield";
import {
  formatAttackFamily,
  formatFlightLevel,
  formatUtcTime,
  riskColor,
  severityStyle,
} from "../utils/aviation";
import { AircraftMarker } from "./AircraftMarker";
import { ProvenanceBadge } from "./ProvenanceBadge";

interface RadarViewProps {
  sessionId: string | null;
  sessionStatus: ReplayStatus;
  backendOnline: boolean;
  backendError: string | null;
  startingReplay: boolean;
  onRetryHealth: () => void;
  aircraft: Record<string, LiveAircraft>;
  alerts: LiveAlert[];
  lastLatencyMs: number | null;
  selectedIcao: string | null;
  followSelected: boolean;
  onDisengageFollow: () => void;
  onSelectAircraft: (icao24: string, alertId?: number | null) => void;
  onStartReplay: (speed: number) => Promise<void>;
  onPauseReplay: () => Promise<void>;
  onResumeReplay: () => Promise<void>;
  onStopReplay: () => Promise<void>;
  onChangeSpeed: (speed: number) => Promise<void>;
  speed: number;
}

type AlertFilter = "ALL" | "CRITICAL" | "ELEVATED" | "SIMULATED";

const ATTACK_OPTIONS: { value: AttackFamily; label: string; desc: string }[] = [
  { value: "ghost", label: "Ghost Aircraft", desc: "Spawns shadow track near victim" },
  { value: "drift", label: "Gradual Drift", desc: "Progressively displaces trajectory" },
  { value: "replay", label: "Replay Attack", desc: "Re-emits past trajectory segment" },
  { value: "icao_spoofing", label: "ICAO Spoofing", desc: "Hijacks donor ICAO24 identity" },
  { value: "pgd", label: "PGD Adversarial", desc: "Perturbs velocity/heading vs LSTM" },
];

const ESRI_DARK_BASE =
  "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const ESRI_DARK_LABELS =
  "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}";
const ESRI_ATTRIBUTION =
  "Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ, HERE, Garmin, USGS";

function pickPrimaryCluster(list: LiveAircraft[]): LiveAircraft[] {
  if (list.length <= 1) return list;
  // Group tracks within 6 degrees of each anchor and pick the largest cluster
  let bestCluster: LiveAircraft[] = [list[0]];
  for (const anchor of list) {
    const cluster = list.filter(
      (a) =>
        Math.abs(a.latitude - anchor.latitude) <= 6.0 &&
        Math.abs(a.longitude - anchor.longitude) <= 6.0
    );
    if (cluster.length > bestCluster.length) {
      bestCluster = cluster;
    }
  }
  return bestCluster;
}
const RANGE_RINGS_NM = [25, 50, 100, 150];
const NM_TO_METERS = 1852;

function destinationPoint(
  latDeg: number,
  lonDeg: number,
  bearingDeg: number,
  distanceMeters: number
): [number, number] {
  const R = 6371000;
  const brng = (bearingDeg * Math.PI) / 180;
  const lat1 = (latDeg * Math.PI) / 180;
  const lon1 = (lonDeg * Math.PI) / 180;
  const dR = distanceMeters / R;
  const lat2 = Math.asin(
    Math.sin(lat1) * Math.cos(dR) + Math.cos(lat1) * Math.sin(dR) * Math.cos(brng)
  );
  const lon2 =
    lon1 +
    Math.atan2(
      Math.sin(brng) * Math.sin(dR) * Math.cos(lat1),
      Math.cos(dR) - Math.sin(lat1) * Math.sin(lat2)
    );
  return [(lat2 * 180) / Math.PI, (lon2 * 180) / Math.PI];
}

const RadarGridOverlay: React.FC<{ center: [number, number]; visible: boolean }> = React.memo(
  ({ center, visible }) => {
    const spokes = useMemo(() => {
      const maxMeters = RANGE_RINGS_NM[RANGE_RINGS_NM.length - 1] * NM_TO_METERS;
      return Array.from({ length: 12 }, (_, i) => {
        const bearing = i * 30;
        const end = destinationPoint(center[0], center[1], bearing, maxMeters);
        return [center, end] as [[number, number], [number, number]];
      });
    }, [center[0], center[1]]);

    const labelIcons = useMemo(
      () =>
        RANGE_RINGS_NM.map((nm) => ({
          nm,
          pos: destinationPoint(center[0], center[1], 0, nm * NM_TO_METERS),
          icon: L.divIcon({
            className: "sky-range-label",
            html: `<span style="font-family:'JetBrains Mono',monospace;font-size:9px;color:rgba(6,182,212,0.55);background:rgba(6,10,19,0.65);padding:0 4px;border-radius:2px;white-space:nowrap;">${nm} NM</span>`,
            iconSize: [44, 14],
            iconAnchor: [22, 7],
          }),
        })),
      [center[0], center[1]]
    );

    if (!visible) return null;

    return (
      <LayerGroup>
        {RANGE_RINGS_NM.map((nm) => (
          <Circle
            key={`ring-${nm}`}
            center={center}
            radius={nm * NM_TO_METERS}
            interactive={false}
            pathOptions={{
              color: "#06B6D4",
              weight: 1,
              opacity: 0.22,
              dashArray: "4 6",
              fill: false,
            }}
          />
        ))}
        {spokes.map((seg, idx) => (
          <Polyline
            key={`spoke-${idx}`}
            positions={seg}
            interactive={false}
            pathOptions={{
              color: "#06B6D4",
              weight: 1,
              opacity: 0.12,
            }}
          />
        ))}
        {labelIcons.map((lbl) => (
          <Marker
            key={`lbl-${lbl.nm}`}
            position={lbl.pos}
            icon={lbl.icon}
            interactive={false}
          />
        ))}
      </LayerGroup>
    );
  }
);

RadarGridOverlay.displayName = "RadarGridOverlay";

const MapController: React.FC<{
  flyTarget: { lat: number; lon: number; seq: number } | null;
  aircraft: Record<string, LiveAircraft>;
  selectedIcao: string | null;
  followSelected: boolean;
  onDisengageFollow: () => void;
}> = ({ flyTarget, aircraft, selectedIcao, followSelected, onDisengageFollow }) => {
  const map = useMap();
  const hasAutoFittedRef = useRef(false);
  const lastFlySeqRef = useRef<number>(0);

  useMapEvents({
    dragstart: () => {
      if (followSelected) {
        onDisengageFollow();
      }
    },
  });

  // Reset initial auto-fit when airspace is cleared (new replay session)
  useEffect(() => {
    if (Object.keys(aircraft).length === 0) {
      hasAutoFittedRef.current = false;
    }
  }, [aircraft]);

  // Fly only when an alert/search explicitly requests a new sequence id
  useEffect(() => {
    if (flyTarget && flyTarget.seq !== lastFlySeqRef.current) {
      lastFlySeqRef.current = flyTarget.seq;
      map.flyTo([flyTarget.lat, flyTarget.lon], Math.max(map.getZoom(), 9), {
        duration: 0.65,
      });
    }
  }, [flyTarget, map]);

  // Fit bounds once to the densest regional sector when the first aircraft arrive
  useEffect(() => {
    const list = Object.values(aircraft);
    if (!hasAutoFittedRef.current && list.length > 0) {
      const cluster = pickPrimaryCluster(list);
      const bounds = L.latLngBounds(cluster.map((a) => [a.latitude, a.longitude]));
      if (bounds.isValid()) {
        map.fitBounds(bounds, { padding: [110, 110], maxZoom: 8 });
        hasAutoFittedRef.current = true;
      }
    }
  }, [aircraft, map]);

  // Follow-lock selected aircraft smoothly while preserving zoom
  const tracked = selectedIcao ? aircraft[selectedIcao] : undefined;
  useEffect(() => {
    if (followSelected && tracked) {
      map.panTo([tracked.latitude, tracked.longitude], {
        animate: true,
        duration: 0.4,
        noMoveStart: true,
      });
    }
  }, [followSelected, tracked?.latitude, tracked?.longitude, map]);

  return null;
};

export const RadarView: React.FC<RadarViewProps> = ({
  sessionId,
  sessionStatus,
  backendOnline,
  backendError,
  startingReplay,
  onRetryHealth,
  aircraft,
  alerts,
  lastLatencyMs,
  selectedIcao,
  followSelected,
  onDisengageFollow,
  onSelectAircraft,
  onStartReplay,
  onPauseReplay,
  onResumeReplay,
  onStopReplay,
  onChangeSpeed,
  speed,
}) => {
  const [showLabels, setShowLabels] = useState(true);
  const [showRadarGrid, setShowRadarGrid] = useState(true);
  const [alertFilter, setAlertFilter] = useState<AlertFilter>("ALL");
  const [flyTarget, setFlyTarget] = useState<{ lat: number; lon: number; seq: number } | null>(
    null
  );

  // Attack injector state
  const [injectorOpen, setInjectorOpen] = useState(false);
  const [attackFamily, setAttackFamily] = useState<AttackFamily>("drift");
  const [attackTarget, setAttackTarget] = useState<string>("");
  const [attackMessages, setAttackMessages] = useState<number>(60);
  const [injecting, setInjecting] = useState(false);
  const [toast, setToast] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  const aircraftList = useMemo(() => Object.values(aircraft), [aircraft]);

  // Keep radar range rings anchored to the primary sector centroid (or selected aircraft when following)
  const sectorCenterRef = useRef<[number, number]>([51.2, 0.0]);
  const radarCenter = useMemo<[number, number]>(() => {
    if (followSelected && selectedIcao && aircraft[selectedIcao]) {
      return [aircraft[selectedIcao].latitude, aircraft[selectedIcao].longitude];
    }
    if (aircraftList.length > 0 && sectorCenterRef.current[0] === 51.2 && sectorCenterRef.current[1] === 0.0) {
      const cluster = pickPrimaryCluster(aircraftList);
      const avgLat = cluster.reduce((s, a) => s + a.latitude, 0) / cluster.length;
      const avgLon = cluster.reduce((s, a) => s + a.longitude, 0) / cluster.length;
      sectorCenterRef.current = [avgLat, avgLon];
    }
    if (aircraftList.length === 0) {
      sectorCenterRef.current = [51.2, 0.0];
    }
    return sectorCenterRef.current;
  }, [followSelected, selectedIcao, aircraft, aircraftList]);

  const highRiskCount = useMemo(
    () => aircraftList.filter((a) => a.risk_score >= 70).length,
    [aircraftList]
  );

  const integrityPct = useMemo(() => {
    if (aircraftList.length === 0) return 100;
    const clean = aircraftList.filter((a) => a.risk_score < 35).length;
    return Math.round((clean / aircraftList.length) * 100);
  }, [aircraftList]);

  const filteredAlerts = useMemo(() => {
    return alerts.filter((a) => {
      if (alertFilter === "CRITICAL")
        return a.risk_score >= 70 || a.severity === "critical" || a.severity === "high";
      if (alertFilter === "ELEVATED") return a.risk_score >= 35 && a.risk_score < 70;
      if (alertFilter === "SIMULATED")
        return a.data_source === "simulated_attack" || a.data_source === "adversarial_perturbed";
      return true;
    });
  }, [alerts, alertFilter]);

  const showToast = (kind: "ok" | "err", text: string) => {
    setToast({ kind, text });
    window.setTimeout(() => setToast(null), 4500);
  };

  const handleLaunchReplay = async (requestedSpeed: number) => {
    try {
      await onStartReplay(requestedSpeed);
      showToast("ok", `Live replay session launched (${requestedSpeed}x speed).`);
    } catch (err) {
      showToast("err", err instanceof Error ? err.message : "Failed to start replay session.");
    }
  };

  const handleInject = async () => {
    if (!sessionId || sessionStatus !== "running") {
      showToast("err", "Start a live replay session first.");
      return;
    }
    setInjecting(true);
    try {
      const res = await api.injectAttack({
        session_id: sessionId,
        family: attackFamily,
        target: attackTarget || null,
        messages: attackMessages,
      });
      showToast(
        "ok",
        `Injected ${res.attack.family.toUpperCase()} on ${res.attack.icao24.toUpperCase()} (${res.attack.messages} msgs)`
      );
      setInjectorOpen(false);
    } catch (err) {
      showToast("err", err instanceof Error ? err.message : "Injection failed");
    } finally {
      setInjecting(false);
    }
  };

  const handleAlertClick = (alert: LiveAlert) => {
    const ac = aircraft[alert.icao24];
    if (ac) {
      setFlyTarget({ lat: ac.latitude, lon: ac.longitude, seq: Date.now() });
    }
    onSelectAircraft(alert.icao24, alert.id ?? null);
  };

  const isIdle =
    aircraftList.length === 0 &&
    sessionStatus !== "running" &&
    sessionStatus !== "paused";

  return (
    <div className="relative flex-1 overflow-hidden bg-[#060A13]">
      {/* Full-Viewport Dark Radar Map */}
      <MapContainer
        center={[51.2, 0.0]}
        zoom={6}
        zoomControl={true}
        className="h-full w-full z-0"
      >
        <TileLayer
          attribution={ESRI_ATTRIBUTION}
          url={ESRI_DARK_BASE}
          maxNativeZoom={16}
          maxZoom={18}
        />
        <TileLayer
          url={ESRI_DARK_LABELS}
          maxNativeZoom={16}
          maxZoom={18}
          opacity={0.75}
        />
        <MapController
          flyTarget={flyTarget}
          aircraft={aircraft}
          selectedIcao={selectedIcao}
          followSelected={followSelected}
          onDisengageFollow={onDisengageFollow}
        />

        <RadarGridOverlay center={radarCenter} visible={showRadarGrid} />

        {/* Trajectory Polylines */}
        {aircraftList.map((ac) => {
          if (ac.trail.length < 2) return null;
          const color = riskColor(ac.risk_score);
          const positions = ac.trail.map(([lat, lon]) => [lat, lon] as [number, number]);
          return (
            <Polyline
              key={`trail-${ac.icao24}`}
              positions={positions}
              pathOptions={{
                color,
                weight: ac.icao24 === selectedIcao ? 2.5 : 1.5,
                opacity: ac.icao24 === selectedIcao ? 0.9 : 0.45,
                dashArray: ac.data_source === "simulated_attack" ? "4 4" : undefined,
              }}
            />
          );
        })}

        {/* Smooth In-Place Aircraft Markers */}
        {aircraftList.map((ac) => (
          <AircraftMarker
            key={ac.icao24}
            aircraft={ac}
            isSelected={ac.icao24 === selectedIcao}
            showLabels={showLabels}
            onSelect={(id) => onSelectAircraft(id)}
          />
        ))}
      </MapContainer>

      {/* Top Floating KPI Strip + Layer Toggles */}
      <div className="pointer-events-none absolute top-3 left-14 right-4 z-20 flex flex-wrap items-center justify-between gap-3">
        <div className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-lg border border-slate-800/80 bg-slate-950/80 px-3 py-2 shadow-xl backdrop-blur-md">
          <div className="flex items-center gap-2 pr-3 border-r border-slate-800">
            <Radio className="h-4 w-4 text-cyan-400" />
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-500">
                Active Tracks
              </div>
              <div className="font-mono text-sm font-bold text-slate-100 tabular-nums">
                {aircraftList.length}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 px-3 border-r border-slate-800">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-500">
                Airspace Integrity
              </div>
              <div className="font-mono text-sm font-bold text-emerald-400 tabular-nums">
                {integrityPct}%
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 px-3 border-r border-slate-800">
            <AlertOctagon className="h-4 w-4 text-red-400" />
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-500">
                High-Risk Tracks
              </div>
              <div
                className={`font-mono text-sm font-bold tabular-nums ${
                  highRiskCount > 0 ? "text-red-400" : "text-slate-200"
                }`}
              >
                {highRiskCount}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 pl-2">
            <Gauge className="h-4 w-4 text-cyan-400" />
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-500">
                Inference Latency
              </div>
              <div className="font-mono text-sm font-bold text-cyan-300 tabular-nums">
                {lastLatencyMs != null ? `${lastLatencyMs.toFixed(1)} ms` : "-- ms"}
              </div>
            </div>
          </div>
        </div>

        <div className="pointer-events-auto flex items-center gap-2">
          <button
            onClick={() => setShowRadarGrid((v) => !v)}
            className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 font-mono text-xs shadow-xl backdrop-blur-md transition ${
              showRadarGrid
                ? "border-cyan-500/40 bg-slate-950/85 text-cyan-300"
                : "border-slate-800/80 bg-slate-950/80 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Radar className="h-3.5 w-3.5" />
            {showRadarGrid ? "RANGE RINGS: ON" : "RANGE RINGS: OFF"}
          </button>

          <button
            onClick={() => setShowLabels((v) => !v)}
            className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 font-mono text-xs shadow-xl backdrop-blur-md transition ${
              showLabels
                ? "border-cyan-500/40 bg-slate-950/85 text-cyan-300"
                : "border-slate-800/80 bg-slate-950/80 text-slate-400 hover:text-slate-200"
            }`}
          >
            {showLabels ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            {showLabels ? "DATA BLOCKS: ON" : "DATA BLOCKS: OFF"}
          </button>
        </div>
      </div>

      {/* Offline Banner OR Idle 1-Click Replay CTA */}
      {!backendOnline && (
        <div className="pointer-events-auto absolute top-24 left-1/2 z-30 w-[480px] max-w-[90vw] -translate-x-1/2 rounded-xl border border-red-500/40 bg-slate-950/92 p-5 shadow-2xl backdrop-blur-xl">
          <div className="flex items-start gap-3">
            <WifiOff className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
            <div className="flex-1">
              <h2 className="font-mono text-xs font-bold uppercase tracking-wider text-red-300">
                FastAPI Backend Unreachable
              </h2>
              <p className="mt-1 text-xs text-slate-300">
                {backendError ||
                  "Cannot reach /api/v1/health. Ensure the backend service is running on port 8000."}
              </p>
              <button
                onClick={onRetryHealth}
                className="mt-3 inline-flex items-center gap-1.5 rounded border border-red-500/40 bg-red-500/15 px-3 py-1.5 font-mono text-xs text-red-200 transition hover:bg-red-500/25"
              >
                <RefreshCw className="h-3.5 w-3.5" /> RETRY CONNECTION
              </button>
            </div>
          </div>
        </div>
      )}

      {backendOnline && isIdle && (
        <div className="pointer-events-auto absolute top-1/2 left-1/2 z-20 w-[440px] max-w-[90vw] -translate-x-1/2 -translate-y-1/2 rounded-xl border border-cyan-500/30 bg-slate-950/88 p-6 text-center shadow-2xl backdrop-blur-xl">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-cyan-500/40 bg-cyan-500/10 text-cyan-400">
            <Radar className="h-6 w-6" />
          </div>
          <h2 className="mt-3 text-sm font-semibold tracking-wide text-slate-100">
            Airspace Radar on Standby
          </h2>
          <p className="mt-1.5 font-mono text-xs text-slate-400">
            Start a real-time ADS-B telemetry replay session to stream tracks, run ML + physics fusion, and test live attack injections.
          </p>
          <button
            onClick={() => handleLaunchReplay(speed)}
            disabled={startingReplay}
            className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-lg border border-emerald-500/50 bg-emerald-500/20 px-4 py-2.5 font-mono text-xs font-bold tracking-wider text-emerald-200 shadow-[0_0_20px_rgba(16,185,129,0.2)] transition hover:bg-emerald-500/30 disabled:opacity-60"
          >
            {startingReplay ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                INITIALIZING REPLAY STREAM...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                LAUNCH LIVE REPLAY SESSION
              </>
            )}
          </button>
        </div>
      )}

      {/* Right Floating Live Alert Feed */}
      <div className="pointer-events-auto absolute top-20 right-4 bottom-24 z-20 flex w-80 flex-col rounded-lg border border-slate-800/80 bg-slate-950/80 shadow-2xl backdrop-blur-md">
        <div className="flex items-center justify-between border-b border-slate-800/80 px-3.5 py-2.5">
          <div className="flex items-center gap-2">
            <Activity className="h-3.5 w-3.5 text-red-400" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Live Threat Feed
            </span>
          </div>
          <span className="font-mono text-[10px] text-slate-400 tabular-nums">
            {filteredAlerts.length} alerts
          </span>
        </div>

        {/* Severity Filter Pills */}
        <div className="flex items-center gap-1 border-b border-slate-800/60 px-2.5 py-2">
          {(["ALL", "CRITICAL", "ELEVATED", "SIMULATED"] as AlertFilter[]).map((f) => (
            <button
              key={f}
              onClick={() => setAlertFilter(f)}
              className={`flex-1 rounded py-1 font-mono text-[10px] font-medium transition ${
                alertFilter === f
                  ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                  : "text-slate-400 hover:bg-slate-800/60 border border-transparent"
              }`}
            >
              {f}
            </button>
          ))}
        </div>

        {/* Scrollable Alert Cards */}
        <div className="flex-1 space-y-2 overflow-y-auto p-2.5">
          {filteredAlerts.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center px-4 text-center">
              <ShieldCheck className="h-7 w-7 text-slate-700" />
              <p className="mt-2 font-mono text-xs text-slate-500">
                {sessionStatus === "running"
                  ? "Monitoring airspace. No alerts matching filter."
                  : "No live alerts yet. Launch replay to monitor traffic."}
              </p>
            </div>
          ) : (
            filteredAlerts.map((alert) => {
              const sev = severityStyle(alert.severity);
              return (
                <button
                  key={alert.key}
                  onClick={() => handleAlertClick(alert)}
                  className="w-full rounded border border-slate-800/90 bg-slate-900/65 p-2.5 text-left transition hover:border-cyan-500/50 hover:bg-slate-900"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-bold text-slate-100 uppercase">
                        {alert.icao24}
                      </span>
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase ${sev.bg} ${sev.text} ${sev.border}`}
                      >
                        {sev.label}
                      </span>
                    </div>
                    <span
                      className="font-mono text-xs font-bold tabular-nums"
                      style={{ color: riskColor(alert.risk_score) }}
                    >
                      {Math.round(alert.risk_score)}
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between">
                    <span className="font-mono text-[10px] text-cyan-300">
                      {formatAttackFamily(alert.attack_type)}
                    </span>
                    <ProvenanceBadge source={alert.data_source} compact />
                  </div>
                  <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-slate-500 tabular-nums">
                    <span>{formatUtcTime(alert.timestamp)}</span>
                    <span className="flex items-center gap-1 text-cyan-400/80">
                      <Crosshair className="h-2.5 w-2.5" /> Inspect
                    </span>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>

      {/* Toast Notification */}
      {toast && (
        <div
          className={`fixed bottom-20 left-1/2 z-50 -translate-x-1/2 rounded-lg border px-4 py-2 font-mono text-xs shadow-2xl backdrop-blur-md ${
            toast.kind === "ok"
              ? "border-cyan-500/50 bg-slate-950/90 text-cyan-300"
              : "border-red-500/50 bg-slate-950/90 text-red-300"
          }`}
        >
          {toast.text}
        </div>
      )}

      {/* Bottom Floating Replay & Simulation Deck */}
      <div className="pointer-events-auto absolute bottom-4 left-1/2 z-30 -translate-x-1/2">
        {/* Collapsible Attack Injector Popover */}
        {injectorOpen && (
          <div className="mb-2.5 w-[440px] max-w-[92vw] rounded-lg border border-slate-700/90 bg-slate-950/95 p-4 shadow-2xl backdrop-blur-xl">
            <div className="mb-3 flex items-center justify-between border-b border-slate-800 pb-2">
              <div className="flex items-center gap-2">
                <Zap className="h-4 w-4 text-amber-400" />
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-100">
                  Demo Attack Injector (Software Simulation)
                </span>
              </div>
              <button
                onClick={() => setInjectorOpen(false)}
                className="font-mono text-[10px] text-slate-400 hover:text-slate-200"
              >
                CLOSE
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block font-mono text-[10px] uppercase text-slate-400">
                  Attack Family
                </label>
                <select
                  value={attackFamily}
                  onChange={(e) => setAttackFamily(e.target.value as AttackFamily)}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                >
                  {ATTACK_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
                <p className="mt-1 text-[10px] text-slate-500">
                  {ATTACK_OPTIONS.find((o) => o.value === attackFamily)?.desc}
                </p>
              </div>

              <div>
                <label className="block font-mono text-[10px] uppercase text-slate-400">
                  Target Aircraft (ICAO24)
                </label>
                <select
                  value={attackTarget}
                  onChange={(e) => setAttackTarget(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                >
                  <option value="">Auto-select active track</option>
                  {aircraftList.map((a) => (
                    <option key={a.icao24} value={a.icao24}>
                      {a.icao24.toUpperCase()} ({formatFlightLevel(a.altitude)})
                    </option>
                  ))}
                </select>

                <div className="mt-2 flex items-center justify-between gap-2">
                  <label className="font-mono text-[10px] uppercase text-slate-400">
                    Duration (msgs)
                  </label>
                  <input
                    type="number"
                    min={10}
                    max={300}
                    value={attackMessages}
                    onChange={(e) => setAttackMessages(Number(e.target.value) || 60)}
                    className="w-20 rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-xs text-slate-100 tabular-nums"
                  />
                </div>
              </div>
            </div>

            <button
              onClick={handleInject}
              disabled={injecting || sessionStatus !== "running"}
              className="mt-3 flex w-full items-center justify-center gap-2 rounded border border-red-500/50 bg-red-500/20 py-2 font-mono text-xs font-semibold text-red-200 transition hover:bg-red-500/30 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Zap className="h-3.5 w-3.5" />
              {injecting ? "INJECTING..." : "TRIGGER SIMULATED ATTACK"}
            </button>
          </div>
        )}

        {/* Main Deck Bar */}
        <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-800/90 bg-slate-950/85 px-3.5 py-2 shadow-2xl backdrop-blur-md">
          {sessionStatus === "running" ? (
            <button
              onClick={onPauseReplay}
              className="flex items-center gap-1.5 rounded border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 font-mono text-xs font-semibold text-amber-300 transition hover:bg-amber-500/25"
            >
              <Pause className="h-3.5 w-3.5" /> PAUSE
            </button>
          ) : sessionStatus === "paused" ? (
            <button
              onClick={onResumeReplay}
              className="flex items-center gap-1.5 rounded border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 font-mono text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/25"
            >
              <Play className="h-3.5 w-3.5" /> RESUME
            </button>
          ) : (
            <button
              onClick={() => handleLaunchReplay(speed)}
              disabled={!backendOnline || startingReplay}
              className="flex items-center gap-1.5 rounded border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 font-mono text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/25 disabled:opacity-40"
            >
              {startingReplay ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              {startingReplay ? "STARTING..." : "START REPLAY"}
            </button>
          )}

          {(sessionStatus === "running" || sessionStatus === "paused") && (
            <button
              onClick={onStopReplay}
              className="flex items-center gap-1.5 rounded border border-slate-700 bg-slate-900/80 px-2.5 py-1.5 font-mono text-xs text-slate-300 transition hover:border-red-500/40 hover:text-red-300"
            >
              <Square className="h-3 w-3" /> STOP
            </button>
          )}

          <div className="h-5 w-px bg-slate-800" />

          {/* Speed Selector */}
          <div className="flex items-center gap-1">
            {[1, 2, 5, 10].map((mult) => (
              <button
                key={mult}
                onClick={() => onChangeSpeed(mult)}
                className={`rounded px-2 py-1 font-mono text-[11px] tabular-nums transition ${
                  speed === mult
                    ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                    : "text-slate-400 hover:bg-slate-800/70 border border-transparent"
                }`}
              >
                {mult}x
              </button>
            ))}
          </div>

          <div className="h-5 w-px bg-slate-800" />

          {/* Demo Attack Injector Toggle */}
          <button
            onClick={() => setInjectorOpen((v) => !v)}
            className={`flex items-center gap-1.5 rounded border px-3 py-1.5 font-mono text-xs font-medium transition ${
              injectorOpen
                ? "border-amber-500/50 bg-amber-500/20 text-amber-200"
                : "border-slate-700 bg-slate-900/80 text-slate-200 hover:border-amber-500/40 hover:text-amber-300"
            }`}
          >
            <Zap className="h-3.5 w-3.5 text-amber-400" />
            Demo Attack Injector
            {injectorOpen ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronUp className="h-3.5 w-3.5" />
            )}
          </button>
        </div>
      </div>
    </div>
  );
};
