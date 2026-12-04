import React, { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import {
  Circle,
  CircleMarker,
  LayerGroup,
  MapContainer,
  Marker,
  Polyline,
  Rectangle,
  TileLayer,
  useMap,
  useMapEvents,
} from "react-leaflet";
import "leaflet/dist/leaflet.css";
import {
  Activity,
  AlertOctagon,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Compass,
  Crosshair,
  Eye,
  EyeOff,
  Gauge,
  List,
  Loader2,
  MapPin,
  Navigation2,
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
  AIRSPACE_SECTORS,
  NM_TO_METERS,
  bearingAndRangeNm,
  destinationPoint,
  findSectorForPoint,
  formatAttackFamily,
  formatFlightLevel,
  formatHeading,
  formatKnots,
  formatLatLon,
  formatUtcTime,
  riskColor,
  severityStyle,
  verticalTrendArrow,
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

const ATTACK_OPTIONS: {
  value: AttackFamily;
  label: string;
  preset: string;
  defaultMessages: number;
  desc: string;
}[] = [
  {
    value: "drift",
    label: "Gradual Drift",
    preset: "Corridor Drift",
    defaultMessages: 80,
    desc: "Progressively displaces trajectory off airway",
  },
  {
    value: "ghost",
    label: "Ghost Aircraft",
    preset: "Phantom Ghost",
    defaultMessages: 60,
    desc: "Spawns physically plausible shadow track",
  },
  {
    value: "replay",
    label: "Replay Attack",
    preset: "Replay Hijack",
    defaultMessages: 60,
    desc: "Re-emits past trajectory segment later in time",
  },
  {
    value: "icao_spoofing",
    label: "ICAO Spoofing",
    preset: "Donor Identity Swap",
    defaultMessages: 60,
    desc: "Hijacks donor ICAO24 transponder identity",
  },
  {
    value: "pgd",
    label: "PGD Adversarial",
    preset: "Adaptive PGD Evasion",
    defaultMessages: 40,
    desc: "Perturbs velocity/heading against sequence model",
  },
];

const ESRI_DARK_BASE =
  "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const ESRI_DARK_LABELS =
  "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}";
const ESRI_ATTRIBUTION =
  "Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ, HERE, Garmin, USGS";

function pickPrimaryCluster(list: LiveAircraft[]): LiveAircraft[] {
  if (list.length <= 1) return list;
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

    const compassTicks = useMemo(() => {
      const outerMeters = RANGE_RINGS_NM[RANGE_RINGS_NM.length - 1] * NM_TO_METERS;
      const innerMinor = outerMeters * 0.97;
      const innerMajor = outerMeters * 0.94;
      return Array.from({ length: 36 }, (_, i) => {
        const deg = i * 10;
        const isMajor = deg % 30 === 0;
        const start = destinationPoint(center[0], center[1], deg, isMajor ? innerMajor : innerMinor);
        const end = destinationPoint(center[0], center[1], deg, outerMeters);
        return { deg, isMajor, seg: [start, end] as [[number, number], [number, number]] };
      });
    }, [center[0], center[1]]);

    const compassLabels = useMemo(() => {
      const labelDist = RANGE_RINGS_NM[RANGE_RINGS_NM.length - 1] * NM_TO_METERS * 1.055;
      return Array.from({ length: 12 }, (_, i) => {
        const deg = i * 30;
        const text = `${String(deg).padStart(3, "0")}°`;
        return {
          deg,
          pos: destinationPoint(center[0], center[1], deg, labelDist),
          icon: L.divIcon({
            className: "sky-range-label",
            html: `<span style="font-family:'JetBrains Mono',monospace;font-size:9px;font-weight:600;color:rgba(34,211,238,0.62);letter-spacing:0.06em;white-space:nowrap;">${text}</span>`,
            iconSize: [32, 14],
            iconAnchor: [16, 7],
          }),
        };
      });
    }, [center[0], center[1]]);

    const labelIcons = useMemo(
      () =>
        RANGE_RINGS_NM.map((nm) => ({
          nm,
          pos: destinationPoint(center[0], center[1], 45, nm * NM_TO_METERS),
          icon: L.divIcon({
            className: "sky-range-label",
            html: `<span style="font-family:'JetBrains Mono',monospace;font-size:8.5px;color:rgba(34,211,238,0.68);background:rgba(4,8,16,0.78);border:1px solid rgba(34,211,238,0.2);padding:0 4px;border-radius:2px;white-space:nowrap;">${nm} NM</span>`,
            iconSize: [44, 14],
            iconAnchor: [22, 7],
          }),
        })),
      [center[0], center[1]]
    );

    if (!visible) return null;

    return (
      <LayerGroup>
        {RANGE_RINGS_NM.map((nm, idx) => (
          <Circle
            key={`ring-${nm}`}
            center={center}
            radius={nm * NM_TO_METERS}
            interactive={false}
            pathOptions={{
              color: "#22D3EE",
              weight: idx === RANGE_RINGS_NM.length - 1 ? 1.2 : 1,
              opacity: idx === RANGE_RINGS_NM.length - 1 ? 0.34 : 0.2,
              dashArray: idx === RANGE_RINGS_NM.length - 1 ? undefined : "4 6",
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
              color: "#22D3EE",
              weight: 1,
              opacity: 0.11,
            }}
          />
        ))}
        {compassTicks.map((t) => (
          <Polyline
            key={`tick-${t.deg}`}
            positions={t.seg}
            interactive={false}
            pathOptions={{
              color: "#22D3EE",
              weight: t.isMajor ? 1.4 : 0.9,
              opacity: t.isMajor ? 0.45 : 0.25,
            }}
          />
        ))}
        {compassLabels.map((lbl) => (
          <Marker
            key={`brg-${lbl.deg}`}
            position={lbl.pos}
            icon={lbl.icon}
            interactive={false}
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
        <CircleMarker
          center={center}
          radius={3}
          interactive={false}
          pathOptions={{ color: "#22D3EE", weight: 1.5, fillColor: "#040810", fillOpacity: 1 }}
        />
      </LayerGroup>
    );
  }
);

RadarGridOverlay.displayName = "RadarGridOverlay";

const AirspaceSectorOverlay: React.FC<{ visible: boolean }> = React.memo(({ visible }) => {
  const fixIcons = useMemo(() => {
    const out: { key: string; pos: [number, number]; icon: L.DivIcon }[] = [];
    for (const sector of AIRSPACE_SECTORS) {
      for (const fix of sector.fixes) {
        const isApt = fix.kind === "airport";
        const svg = isApt
          ? `<svg width="10" height="10" viewBox="0 0 12 12"><circle cx="6" cy="6" r="4" fill="none" stroke="#22D3EE" stroke-width="1.4"/><line x1="6" y1="0" x2="6" y2="12" stroke="#22D3EE" stroke-width="1"/><line x1="0" y1="6" x2="12" y2="6" stroke="#22D3EE" stroke-width="1"/></svg>`
          : `<svg width="8" height="8" viewBox="0 0 10 10"><polygon points="5,1 9,8.5 1,8.5" fill="none" stroke="rgba(148,163,184,0.65)" stroke-width="1.2"/></svg>`;
        out.push({
          key: `${sector.id}-${fix.id}`,
          pos: [fix.lat, fix.lon],
          icon: L.divIcon({
            className: "sky-waypoint-icon",
            html: `<div style="display:flex;align-items:center;gap:3px;pointer-events:none;">
              ${svg}
              <span style="font-family:'JetBrains Mono',monospace;font-size:8px;font-weight:${isApt ? 700 : 500};color:${isApt ? "rgba(34,211,238,0.85)" : "rgba(148,163,184,0.62)"};letter-spacing:0.05em;text-shadow:0 1px 3px #040810;">${fix.id}</span>
            </div>`,
            iconSize: [52, 14],
            iconAnchor: [5, 7],
          }),
        });
      }
    }
    return out;
  }, []);

  if (!visible) return null;

  return (
    <LayerGroup>
      {AIRSPACE_SECTORS.map((sector) => {
        const byId = Object.fromEntries(sector.fixes.map((f) => [f.id, f]));
        return (
          <React.Fragment key={sector.id}>
            <Rectangle
              bounds={sector.bounds}
              interactive={false}
              pathOptions={{
                color: "#06B6D4",
                weight: 1,
                opacity: 0.22,
                dashArray: "6 6",
                fillColor: "#06B6D4",
                fillOpacity: 0.02,
              }}
            />
            {sector.airways.map(([a, b]) => {
              const fa = byId[a];
              const fb = byId[b];
              if (!fa || !fb) return null;
              return (
                <Polyline
                  key={`${sector.id}-${a}-${b}`}
                  positions={[
                    [fa.lat, fa.lon],
                    [fb.lat, fb.lon],
                  ]}
                  interactive={false}
                  pathOptions={{
                    color: "#64748B",
                    weight: 1,
                    opacity: 0.26,
                    dashArray: "3 5",
                  }}
                />
              );
            })}
          </React.Fragment>
        );
      })}
      {fixIcons.map((fx) => (
        <Marker key={fx.key} position={fx.pos} icon={fx.icon} interactive={false} />
      ))}
    </LayerGroup>
  );
});

AirspaceSectorOverlay.displayName = "AirspaceSectorOverlay";

const RadarSweepLayer: React.FC<{ center: [number, number]; visible: boolean }> = ({
  center,
  visible,
}) => {
  const map = useMap();
  const [px, setPx] = useState<{ x: number; y: number }>(() => {
    const p = map.latLngToContainerPoint(center);
    return { x: p.x, y: p.y };
  });

  useEffect(() => {
    const sync = () => {
      const p = map.latLngToContainerPoint(center);
      setPx({ x: p.x, y: p.y });
    };
    sync();
    map.on("move zoom resize viewreset", sync);
    return () => {
      map.off("move zoom resize viewreset", sync);
    };
  }, [map, center[0], center[1]]);

  if (!visible) return null;

  return (
    <div className="pointer-events-none absolute inset-0 z-[450] overflow-hidden">
      <div
        className="sky-radar-sweep"
        style={{ left: `${px.x}px`, top: `${px.y}px` }}
      />
    </div>
  );
};

const MapController: React.FC<{
  flyTarget: { lat: number; lon: number; zoom?: number; seq: number } | null;
  aircraft: Record<string, LiveAircraft>;
  selectedIcao: string | null;
  followSelected: boolean;
  onDisengageFollow: () => void;
  onCursorMove: (coords: { lat: number; lon: number } | null) => void;
}> = ({
  flyTarget,
  aircraft,
  selectedIcao,
  followSelected,
  onDisengageFollow,
  onCursorMove,
}) => {
  const map = useMap();
  const hasAutoFittedRef = useRef(false);
  const lastFlySeqRef = useRef<number>(0);

  useMapEvents({
    dragstart: () => {
      if (followSelected) {
        onDisengageFollow();
      }
    },
    mousemove: (e) => {
      onCursorMove({ lat: e.latlng.lat, lon: e.latlng.lng });
    },
    mouseout: () => {
      onCursorMove(null);
    },
  });

  useEffect(() => {
    if (Object.keys(aircraft).length === 0) {
      hasAutoFittedRef.current = false;
    }
  }, [aircraft]);

  useEffect(() => {
    if (flyTarget && flyTarget.seq !== lastFlySeqRef.current) {
      lastFlySeqRef.current = flyTarget.seq;
      map.flyTo(
        [flyTarget.lat, flyTarget.lon],
        flyTarget.zoom ?? Math.max(map.getZoom(), 9),
        { duration: 0.65 }
      );
    }
  }, [flyTarget, map]);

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
  const [showSweep, setShowSweep] = useState(true);
  const [showFixes, setShowFixes] = useState(true);
  const [showVectors, setShowVectors] = useState(true);
  const [stripOpen, setStripOpen] = useState(true);
  const [alertFilter, setAlertFilter] = useState<AlertFilter>("ALL");
  const [activeSectorId, setActiveSectorId] = useState<string>("auto");
  const [cursorCoords, setCursorCoords] = useState<{ lat: number; lon: number } | null>(
    null
  );
  const [flyTarget, setFlyTarget] = useState<{
    lat: number;
    lon: number;
    zoom?: number;
    seq: number;
  } | null>(null);

  // Attack injector state
  const [injectorOpen, setInjectorOpen] = useState(false);
  const [attackFamily, setAttackFamily] = useState<AttackFamily>("drift");
  const [attackTarget, setAttackTarget] = useState<string>("");
  const [attackMessages, setAttackMessages] = useState<number>(80);
  const [injecting, setInjecting] = useState(false);
  const [toast, setToast] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  const aircraftList = useMemo(
    () =>
      Object.values(aircraft).sort((a, b) => {
        if (b.risk_score !== a.risk_score) return b.risk_score - a.risk_score;
        return a.icao24.localeCompare(b.icao24);
      }),
    [aircraft]
  );

  // Keep radar range rings anchored to selected sector, followed aircraft, or primary cluster centroid
  const sectorCenterRef = useRef<[number, number]>([51.47, -0.454]);
  const radarCenter = useMemo<[number, number]>(() => {
    if (followSelected && selectedIcao && aircraft[selectedIcao]) {
      return [aircraft[selectedIcao].latitude, aircraft[selectedIcao].longitude];
    }
    if (activeSectorId !== "auto") {
      const chosen = AIRSPACE_SECTORS.find((s) => s.id === activeSectorId);
      if (chosen) return chosen.center;
    }
    if (
      aircraftList.length > 0 &&
      sectorCenterRef.current[0] === 51.47 &&
      sectorCenterRef.current[1] === -0.454
    ) {
      const cluster = pickPrimaryCluster(aircraftList);
      const avgLat = cluster.reduce((s, a) => s + a.latitude, 0) / cluster.length;
      const avgLon = cluster.reduce((s, a) => s + a.longitude, 0) / cluster.length;
      sectorCenterRef.current = [avgLat, avgLon];
    }
    if (aircraftList.length === 0) {
      sectorCenterRef.current = [51.47, -0.454];
    }
    return sectorCenterRef.current;
  }, [followSelected, selectedIcao, aircraft, aircraftList, activeSectorId]);

  const highRiskCount = useMemo(
    () => aircraftList.filter((a) => a.risk_score >= 70).length,
    [aircraftList]
  );

  const elevatedCount = useMemo(
    () => aircraftList.filter((a) => a.risk_score >= 35 && a.risk_score < 70).length,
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
      if (alertFilter === "ELEVATED")
        return (a.risk_score >= 35 && a.risk_score < 70) || a.severity === "elevated";
      if (alertFilter === "SIMULATED")
        return a.data_source === "simulated_attack" || a.data_source === "adversarial_perturbed";
      return true;
    });
  }, [alerts, alertFilter]);

  const cursorTelemetry = useMemo(() => {
    if (!cursorCoords) return null;
    const { bearingDeg, rangeNm } = bearingAndRangeNm(
      radarCenter[0],
      radarCenter[1],
      cursorCoords.lat,
      cursorCoords.lon
    );
    const sector = findSectorForPoint(cursorCoords.lat, cursorCoords.lon);
    return {
      coords: formatLatLon(cursorCoords.lat, cursorCoords.lon),
      bearing: `${String(Math.round(bearingDeg) % 360).padStart(3, "0")}°`,
      rangeNm: `${rangeNm.toFixed(1)} NM`,
      sectorLabel: sector ? `${sector.icao} · ${sector.label}` : "ENROUTE SECTOR",
    };
  }, [cursorCoords, radarCenter]);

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

  const handleJumpSector = (sectorId: string) => {
    setActiveSectorId(sectorId);
    if (sectorId === "auto") {
      if (aircraftList.length > 0) {
        const cluster = pickPrimaryCluster(aircraftList);
        const avgLat = cluster.reduce((s, a) => s + a.latitude, 0) / cluster.length;
        const avgLon = cluster.reduce((s, a) => s + a.longitude, 0) / cluster.length;
        setFlyTarget({ lat: avgLat, lon: avgLon, zoom: 7, seq: Date.now() });
      }
      return;
    }
    const sec = AIRSPACE_SECTORS.find((s) => s.id === sectorId);
    if (sec) {
      setFlyTarget({ lat: sec.center[0], lon: sec.center[1], zoom: 8, seq: Date.now() });
    }
  };

  const handleSelectScenario = (opt: (typeof ATTACK_OPTIONS)[number]) => {
    setAttackFamily(opt.value);
    setAttackMessages(opt.defaultMessages);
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

  const handleTrackStripClick = (ac: LiveAircraft) => {
    setFlyTarget({ lat: ac.latitude, lon: ac.longitude, seq: Date.now() });
    onSelectAircraft(ac.icao24);
  };

  const isIdle =
    aircraftList.length === 0 &&
    sessionStatus !== "running" &&
    sessionStatus !== "paused";

  return (
    <div className="relative flex-1 overflow-hidden bg-[#040810]">
      {/* Full-Viewport Dark ATC Radar Scope */}
      <MapContainer
        center={[51.47, -0.454]}
        zoom={7}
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
          opacity={0.7}
        />
        <MapController
          flyTarget={flyTarget}
          aircraft={aircraft}
          selectedIcao={selectedIcao}
          followSelected={followSelected}
          onDisengageFollow={onDisengageFollow}
          onCursorMove={setCursorCoords}
        />

        <AirspaceSectorOverlay visible={showFixes} />
        <RadarGridOverlay center={radarCenter} visible={showRadarGrid} />
        <RadarSweepLayer center={radarCenter} visible={showSweep} />

        {/* Trajectory Polylines + Primary Radar History Dots */}
        {aircraftList.map((ac) => {
          if (ac.trail.length < 2) return null;
          const color = riskColor(ac.risk_score);
          const positions = ac.trail.map(([lat, lon]) => [lat, lon] as [number, number]);
          const historyDots = ac.trail.slice(-14, -1).filter((_, i) => i % 2 === 0);
          return (
            <React.Fragment key={`trail-${ac.icao24}`}>
              <Polyline
                positions={positions}
                pathOptions={{
                  color,
                  weight: ac.icao24 === selectedIcao ? 2.4 : 1.4,
                  opacity: ac.icao24 === selectedIcao ? 0.92 : 0.48,
                  dashArray:
                    ac.data_source === "simulated_attack" ||
                    ac.data_source === "adversarial_perturbed"
                      ? "4 4"
                      : undefined,
                }}
              />
              {historyDots.map(([lat, lon], idx) => (
                <CircleMarker
                  key={`dot-${ac.icao24}-${idx}`}
                  center={[lat, lon]}
                  radius={1.5}
                  interactive={false}
                  pathOptions={{
                    color,
                    weight: 0,
                    fillColor: color,
                    fillOpacity: 0.22 + (idx / historyDots.length) * 0.45,
                  }}
                />
              ))}
            </React.Fragment>
          );
        })}

        {/* Smooth In-Place Aircraft Markers */}
        {aircraftList.map((ac) => (
          <AircraftMarker
            key={ac.icao24}
            aircraft={ac}
            isSelected={ac.icao24 === selectedIcao}
            showLabels={showLabels}
            showVectors={showVectors}
            onSelect={(id) => onSelectAircraft(id)}
          />
        ))}
      </MapContainer>

      {/* Subtle CRT Vignette & Scanline Overlay */}
      <div className="sky-radar-crt pointer-events-none absolute inset-0 z-10" />

      {/* Top Instrument Strip + Sector Jump + Scope Layer Controls */}
      <div className="pointer-events-none absolute top-3 left-14 right-4 z-20 flex flex-wrap items-start justify-between gap-2.5">
        {/* Left: Telemetry KPI Bezel */}
        <div className="sky-bezel pointer-events-auto flex flex-wrap items-center gap-2 rounded-sm px-3 py-1.5">
          <div className="flex items-center gap-2 pr-2.5 border-r border-cyan-500/15">
            <Radio className="h-3.5 w-3.5 text-cyan-400" />
            <div>
              <div className="font-mono text-[9px] uppercase tracking-widest text-slate-500">
                Tracks
              </div>
              <div className="font-mono text-xs font-bold text-slate-100 tabular-nums">
                {aircraftList.length}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 px-2.5 border-r border-cyan-500/15">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
            <div>
              <div className="font-mono text-[9px] uppercase tracking-widest text-slate-500">
                Integrity
              </div>
              <div className="font-mono text-xs font-bold text-emerald-400 tabular-nums">
                {integrityPct}%
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 px-2.5 border-r border-cyan-500/15">
            <AlertOctagon className="h-3.5 w-3.5 text-red-400" />
            <div>
              <div className="font-mono text-[9px] uppercase tracking-widest text-slate-500">
                Crit / Elev
              </div>
              <div className="font-mono text-xs font-bold tabular-nums">
                <span className={highRiskCount > 0 ? "text-red-400" : "text-slate-200"}>
                  {highRiskCount}
                </span>
                <span className="text-slate-600"> / </span>
                <span className={elevatedCount > 0 ? "text-amber-400" : "text-slate-300"}>
                  {elevatedCount}
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 pl-1.5">
            <Gauge className="h-3.5 w-3.5 text-cyan-400" />
            <div>
              <div className="font-mono text-[9px] uppercase tracking-widest text-slate-500">
                Latency
              </div>
              <div className="font-mono text-xs font-bold text-cyan-300 tabular-nums">
                {lastLatencyMs != null ? `${lastLatencyMs.toFixed(1)} ms` : "-- ms"}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Sector Selector + PPI Scope Toggles */}
        <div className="pointer-events-auto flex flex-wrap items-center gap-1.5">
          <div className="sky-bezel flex items-center gap-0.5 rounded-sm p-0.5">
            <button
              onClick={() => handleJumpSector("auto")}
              className={`rounded-sm px-2 py-1 font-mono text-[10px] tracking-wider transition ${
                activeSectorId === "auto"
                  ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/40"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              AUTO
            </button>
            {AIRSPACE_SECTORS.map((sec) => (
              <button
                key={sec.id}
                onClick={() => handleJumpSector(sec.id)}
                title={sec.label}
                className={`rounded-sm px-2 py-1 font-mono text-[10px] tracking-wider transition ${
                  activeSectorId === sec.id
                    ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/40"
                    : "text-slate-400 hover:text-slate-200 border border-transparent"
                }`}
              >
                {sec.icao}
              </button>
            ))}
          </div>

          <button
            onClick={() => setShowSweep((v) => !v)}
            className={`sky-bezel flex items-center gap-1 rounded-sm px-2.5 py-1.5 font-mono text-[10px] tracking-wider transition ${
              showSweep ? "border-cyan-400/45 text-cyan-200" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Compass className="h-3 w-3" />
            SWEEP
          </button>

          <button
            onClick={() => setShowRadarGrid((v) => !v)}
            className={`sky-bezel flex items-center gap-1 rounded-sm px-2.5 py-1.5 font-mono text-[10px] tracking-wider transition ${
              showRadarGrid ? "border-cyan-400/45 text-cyan-200" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Radar className="h-3 w-3" />
            RINGS
          </button>

          <button
            onClick={() => setShowFixes((v) => !v)}
            className={`sky-bezel flex items-center gap-1 rounded-sm px-2.5 py-1.5 font-mono text-[10px] tracking-wider transition ${
              showFixes ? "border-cyan-400/45 text-cyan-200" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <MapPin className="h-3 w-3" />
            FIXES
          </button>

          <button
            onClick={() => setShowVectors((v) => !v)}
            className={`sky-bezel flex items-center gap-1 rounded-sm px-2.5 py-1.5 font-mono text-[10px] tracking-wider transition ${
              showVectors ? "border-cyan-400/45 text-cyan-200" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Navigation2 className="h-3 w-3" />
            60S VEC
          </button>

          <button
            onClick={() => setShowLabels((v) => !v)}
            className={`sky-bezel flex items-center gap-1 rounded-sm px-2.5 py-1.5 font-mono text-[10px] tracking-wider transition ${
              showLabels ? "border-cyan-400/45 text-cyan-200" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            {showLabels ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
            BLOCKS
          </button>
        </div>
      </div>

      {/* Left Collapsible ATC Track Strip Bay */}
      {aircraftList.length > 0 && (
        <div className="pointer-events-auto absolute top-20 left-3 z-20 flex items-start gap-1">
          {stripOpen && (
            <div className="sky-bezel flex max-h-[calc(100vh-14.5rem)] w-64 flex-col rounded-sm">
              <div className="flex items-center justify-between border-b border-cyan-500/15 px-3 py-2">
                <div className="flex items-center gap-1.5">
                  <List className="h-3.5 w-3.5 text-cyan-400" />
                  <span className="font-display text-[11px] font-semibold uppercase tracking-widest text-slate-200">
                    Active Track Strips
                  </span>
                </div>
                <span className="font-mono text-[10px] text-cyan-400 tabular-nums">
                  {aircraftList.length}
                </span>
              </div>
              <div className="flex-1 divide-y divide-slate-800/70 overflow-y-auto">
                {aircraftList.map((ac) => {
                  const color = riskColor(ac.risk_score);
                  const selected = ac.icao24 === selectedIcao;
                  return (
                    <button
                      key={ac.icao24}
                      onClick={() => handleTrackStripClick(ac)}
                      className={`w-full px-2.5 py-2 text-left transition hover:bg-cyan-500/10 ${
                        selected ? "bg-cyan-500/15" : ""
                      }`}
                      style={{ borderLeft: `3px solid ${color}` }}
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono text-xs font-bold text-slate-100 uppercase">
                            {ac.icao24}
                          </span>
                          <ProvenanceBadge source={ac.data_source} compact />
                        </div>
                        <span
                          className="font-mono text-[11px] font-bold tabular-nums"
                          style={{ color }}
                        >
                          {Math.round(ac.risk_score)}
                        </span>
                      </div>
                      <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-slate-400 tabular-nums">
                        <span>
                          {formatFlightLevel(ac.altitude)} {verticalTrendArrow(ac.vertical_rate)}
                        </span>
                        <span>{formatKnots(ac.velocity)}</span>
                        <span>{formatHeading(ac.heading)}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <button
            onClick={() => setStripOpen((v) => !v)}
            title={stripOpen ? "Collapse Track Strips" : "Expand Track Strips"}
            className="sky-bezel flex h-8 w-6 items-center justify-center rounded-sm text-cyan-300 transition hover:bg-cyan-500/15"
          >
            {stripOpen ? <ChevronLeft className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          </button>
        </div>
      )}

      {/* Offline Banner OR Idle Standby CTA */}
      {!backendOnline && (
        <div className="sky-bezel pointer-events-auto absolute top-24 left-1/2 z-30 w-[480px] max-w-[90vw] -translate-x-1/2 rounded-sm border-red-500/45 p-5">
          <div className="flex items-start gap-3">
            <WifiOff className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
            <div className="flex-1">
              <h2 className="font-display text-xs font-bold uppercase tracking-widest text-red-300">
                FastAPI Backend Unreachable
              </h2>
              <p className="mt-1 text-xs text-slate-300">
                {backendError ||
                  "Cannot reach /api/v1/health. Ensure the backend service is running on port 8000."}
              </p>
              <button
                onClick={onRetryHealth}
                className="mt-3 inline-flex items-center gap-1.5 rounded-sm border border-red-500/40 bg-red-500/15 px-3 py-1.5 font-mono text-xs text-red-200 transition hover:bg-red-500/25"
              >
                <RefreshCw className="h-3.5 w-3.5" /> RETRY CONNECTION
              </button>
            </div>
          </div>
        </div>
      )}

      {backendOnline && isIdle && (
        <div className="sky-bezel pointer-events-auto absolute top-1/2 left-1/2 z-20 w-[450px] max-w-[90vw] -translate-x-1/2 -translate-y-1/2 rounded-sm border-cyan-400/35 p-6 text-center">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-cyan-400/45 bg-cyan-500/10 text-cyan-300 shadow-[0_0_24px_rgba(34,211,238,0.2)]">
            <Radar className="h-6 w-6" />
          </div>
          <h2 className="mt-3 font-display text-sm font-bold uppercase tracking-[0.14em] text-slate-100">
            ATC Radar Scope · Standby
          </h2>
          <p className="mt-1.5 font-mono text-[11px] leading-relaxed text-slate-400">
            Initialize the real-time ADS-B &amp; GNSS telemetry stream to render live aircraft tracks, physics envelope checks, and adversarial attack injections.
          </p>
          <button
            onClick={() => handleLaunchReplay(speed)}
            disabled={startingReplay}
            className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-sm border border-emerald-400/50 bg-emerald-500/20 px-4 py-2.5 font-mono text-xs font-bold tracking-widest text-emerald-200 shadow-[0_0_20px_rgba(16,185,129,0.2)] transition hover:bg-emerald-500/30 disabled:opacity-60"
          >
            {startingReplay ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                INITIALIZING TELEMETRY LINK...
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

      {/* Right Floating Live Threat Feed */}
      <div className="sky-bezel pointer-events-auto absolute top-20 right-4 bottom-24 z-20 flex w-80 flex-col rounded-sm">
        <div className="flex items-center justify-between border-b border-cyan-500/15 px-3.5 py-2.5">
          <div className="flex items-center gap-2">
            <Activity className="h-3.5 w-3.5 text-red-400" />
            <span className="font-display text-xs font-semibold uppercase tracking-widest text-slate-200">
              Live Threat Feed
            </span>
          </div>
          <span className="font-mono text-[10px] text-slate-400 tabular-nums">
            {filteredAlerts.length} alerts
          </span>
        </div>

        {/* Severity Filter Pills */}
        <div className="flex items-center gap-1 border-b border-slate-800/70 px-2.5 py-2">
          {(["ALL", "CRITICAL", "ELEVATED", "SIMULATED"] as AlertFilter[]).map((f) => (
            <button
              key={f}
              onClick={() => setAlertFilter(f)}
              className={`flex-1 rounded-sm py-1 font-mono text-[9.5px] font-semibold tracking-wider transition ${
                alertFilter === f
                  ? "border border-cyan-400/45 bg-cyan-500/20 text-cyan-200"
                  : "border border-transparent text-slate-400 hover:bg-slate-800/60"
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
              <p className="mt-2 font-mono text-[11px] text-slate-500">
                {sessionStatus === "running"
                  ? "Monitoring airspace. No alerts matching filter."
                  : "No live alerts yet. Launch replay to monitor traffic."}
              </p>
            </div>
          ) : (
            filteredAlerts.map((alert) => {
              const sev = severityStyle(alert.severity);
              const rColor = riskColor(alert.risk_score);
              return (
                <button
                  key={alert.key}
                  onClick={() => handleAlertClick(alert)}
                  className="w-full rounded-sm border border-slate-800/90 bg-[#040810]/80 p-2.5 text-left transition hover:border-cyan-400/50 hover:bg-slate-900/90"
                  style={{ borderLeft: `3px solid ${rColor}` }}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-bold text-slate-100 uppercase">
                        {alert.icao24}
                      </span>
                      <span
                        className={`rounded-sm border px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase ${sev.bg} ${sev.text} ${sev.border}`}
                      >
                        {sev.label}
                      </span>
                    </div>
                    <span
                      className="font-mono text-xs font-bold tabular-nums"
                      style={{ color: rColor }}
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
                    <span className="flex items-center gap-1 text-cyan-400/85">
                      <Crosshair className="h-2.5 w-2.5" /> Inspect
                    </span>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>

      {/* Bottom-Left Live Cursor Radar Telemetry HUD */}
      <div className="sky-bezel pointer-events-none absolute bottom-4 left-3 z-20 hidden rounded-sm px-3 py-1.5 font-mono text-[10px] text-slate-300 tabular-nums md:block">
        {cursorTelemetry ? (
          <div className="flex items-center gap-2.5">
            <span className="text-cyan-300">{cursorTelemetry.coords}</span>
            <span className="text-slate-600">|</span>
            <span>
              BRG <strong className="text-slate-100">{cursorTelemetry.bearing}</strong> · RNG{" "}
              <strong className="text-slate-100">{cursorTelemetry.rangeNm}</strong>
            </span>
            <span className="text-slate-600">|</span>
            <span className="text-cyan-400/90">{cursorTelemetry.sectorLabel}</span>
          </div>
        ) : (
          <div className="flex items-center gap-2 text-slate-500">
            <span>HUB {formatLatLon(radarCenter[0], radarCenter[1])}</span>
            <span className="text-slate-700">|</span>
            <span>MOVE CURSOR ON SCOPE FOR BRG / RNG</span>
          </div>
        )}
      </div>

      {/* Toast Notification */}
      {toast && (
        <div
          className={`sky-bezel fixed bottom-20 left-1/2 z-50 -translate-x-1/2 rounded-sm px-4 py-2 font-mono text-xs ${
            toast.kind === "ok"
              ? "border-cyan-400/55 text-cyan-200"
              : "border-red-500/55 text-red-300"
          }`}
        >
          {toast.text}
        </div>
      )}

      {/* Bottom Floating Replay & Scenario Simulation Deck */}
      <div className="pointer-events-auto absolute bottom-4 left-1/2 z-30 -translate-x-1/2">
        {injectorOpen && (
          <div className="sky-bezel mb-2.5 w-[490px] max-w-[92vw] rounded-sm border-cyan-500/30 p-4">
            <div className="mb-3 flex items-center justify-between border-b border-slate-800 pb-2">
              <div className="flex items-center gap-2">
                <Zap className="h-4 w-4 text-amber-400" />
                <span className="font-display text-xs font-bold uppercase tracking-widest text-slate-100">
                  Threat Scenario Injector · Software Simulation
                </span>
              </div>
              <button
                onClick={() => setInjectorOpen(false)}
                className="font-mono text-[10px] text-slate-400 hover:text-slate-200"
              >
                CLOSE
              </button>
            </div>

            {/* 1-Click Scenario Presets */}
            <div className="mb-3">
              <div className="mb-1.5 font-mono text-[9.5px] uppercase tracking-wider text-slate-500">
                Scenario Presets
              </div>
              <div className="flex flex-wrap gap-1.5">
                {ATTACK_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => handleSelectScenario(opt)}
                    className={`rounded-sm border px-2 py-1 font-mono text-[10px] transition ${
                      attackFamily === opt.value
                        ? "border-amber-400/55 bg-amber-500/20 text-amber-200"
                        : "border-slate-800 bg-[#040810] text-slate-400 hover:border-slate-700 hover:text-slate-200"
                    }`}
                  >
                    {opt.preset}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block font-mono text-[10px] uppercase text-slate-400">
                  Attack Family
                </label>
                <select
                  value={attackFamily}
                  onChange={(e) => setAttackFamily(e.target.value as AttackFamily)}
                  className="mt-1 w-full rounded-sm border border-slate-700 bg-[#040810] px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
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
                  className="mt-1 w-full rounded-sm border border-slate-700 bg-[#040810] px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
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
                    className="w-20 rounded-sm border border-slate-700 bg-[#040810] px-2 py-1 font-mono text-xs text-slate-100 tabular-nums"
                  />
                </div>
              </div>
            </div>

            <button
              onClick={handleInject}
              disabled={injecting || sessionStatus !== "running"}
              className="mt-3 flex w-full items-center justify-center gap-2 rounded-sm border border-red-500/55 bg-red-500/20 py-2 font-mono text-xs font-semibold tracking-wider text-red-200 transition hover:bg-red-500/30 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Zap className="h-3.5 w-3.5" />
              {injecting ? "INJECTING..." : "TRIGGER SIMULATED ATTACK"}
            </button>
          </div>
        )}

        {/* Main Simulation Control Bar */}
        <div className="sky-bezel flex flex-wrap items-center gap-2 rounded-sm px-3.5 py-2">
          {sessionStatus === "running" ? (
            <button
              onClick={onPauseReplay}
              className="flex items-center gap-1.5 rounded-sm border border-amber-500/45 bg-amber-500/15 px-3 py-1.5 font-mono text-xs font-semibold text-amber-300 transition hover:bg-amber-500/25"
            >
              <Pause className="h-3.5 w-3.5" /> PAUSE
            </button>
          ) : sessionStatus === "paused" ? (
            <button
              onClick={onResumeReplay}
              className="flex items-center gap-1.5 rounded-sm border border-emerald-500/45 bg-emerald-500/15 px-3 py-1.5 font-mono text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/25"
            >
              <Play className="h-3.5 w-3.5" /> RESUME
            </button>
          ) : (
            <button
              onClick={() => handleLaunchReplay(speed)}
              disabled={!backendOnline || startingReplay}
              className="flex items-center gap-1.5 rounded-sm border border-emerald-500/45 bg-emerald-500/15 px-3 py-1.5 font-mono text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/25 disabled:opacity-40"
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
              className="flex items-center gap-1.5 rounded-sm border border-slate-700 bg-[#040810] px-2.5 py-1.5 font-mono text-xs text-slate-300 transition hover:border-red-500/45 hover:text-red-300"
            >
              <Square className="h-3 w-3" /> STOP
            </button>
          )}

          <div className="h-5 w-px bg-cyan-500/15" />

          {/* Speed Selector */}
          <div className="flex items-center gap-1">
            {[1, 2, 5, 10, 20].map((mult) => (
              <button
                key={mult}
                onClick={() => onChangeSpeed(mult)}
                className={`rounded-sm px-2 py-1 font-mono text-[11px] tabular-nums transition ${
                  speed === mult
                    ? "border border-cyan-400/50 bg-cyan-500/20 text-cyan-200"
                    : "border border-transparent text-slate-400 hover:bg-slate-800/70"
                }`}
              >
                {mult}x
              </button>
            ))}
          </div>

          <div className="h-5 w-px bg-cyan-500/15" />

          {/* Threat Scenario Injector Toggle */}
          <button
            onClick={() => setInjectorOpen((v) => !v)}
            className={`flex items-center gap-1.5 rounded-sm border px-3 py-1.5 font-mono text-xs font-medium transition ${
              injectorOpen
                ? "border-amber-400/55 bg-amber-500/20 text-amber-200"
                : "border-slate-700 bg-[#040810] text-slate-200 hover:border-amber-500/45 hover:text-amber-300"
            }`}
          >
            <Zap className="h-3.5 w-3.5 text-amber-400" />
            Threat Injector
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
