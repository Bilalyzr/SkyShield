import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type {
  LiveAircraft,
  LiveAlert,
  ReplayStatus,
  StreamEvent,
} from "../types/skyshield";

const TRAIL_CAP = 80;

export type ConnectionState = "connecting" | "live" | "paused" | "offline";

export interface AirspaceStreamState {
  connectionState: ConnectionState;
  sessionStatus: ReplayStatus;
  aircraft: Record<string, LiveAircraft>;
  alerts: LiveAlert[];
  updatesCount: number;
  lastLatencyMs: number | null;
  clearAirspace: () => void;
}

export function useAirspaceStream(sessionId: string | null): AirspaceStreamState {
  const [connectionState, setConnectionState] = useState<ConnectionState>("offline");
  const [sessionStatus, setSessionStatus] = useState<ReplayStatus>("idle");
  const [aircraft, setAircraft] = useState<Record<string, LiveAircraft>>({});
  const [alerts, setAlerts] = useState<LiveAlert[]>([]);
  const [updatesCount, setUpdatesCount] = useState(0);
  const [lastLatencyMs, setLastLatencyMs] = useState<number | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const unmountedRef = useRef(false);

  const clearAirspace = useCallback(() => {
    setAircraft({});
    setAlerts([]);
    setUpdatesCount(0);
    setLastLatencyMs(null);
  }, []);

  // Hydrate existing persisted tracks when attaching to a session
  useEffect(() => {
    if (!sessionId) {
      setAircraft({});
      setAlerts([]);
      setSessionStatus("idle");
      setConnectionState("offline");
      return;
    }

    let cancelled = false;
    (async () => {
      try {
        const [tracksRes, alertsRes] = await Promise.all([
          api.getTracks(sessionId),
          api.getAlerts({ session_id: sessionId, limit: 150 }),
        ]);
        if (cancelled) return;

        const hydrated: Record<string, LiveAircraft> = {};
        for (const [icao24, entry] of Object.entries(tracksRes.tracks)) {
          const l = entry.latest;
          hydrated[icao24] = {
            icao24,
            session_id: l.session_id,
            timestamp: l.timestamp,
            latitude: l.latitude,
            longitude: l.longitude,
            altitude: l.altitude,
            velocity: l.velocity,
            heading: l.heading,
            vertical_rate: l.vertical_rate,
            risk_score: l.risk_score ?? 0,
            confidence: l.confidence ?? 0,
            severity: l.severity ?? "normal",
            attack_type: l.attack_type ?? "",
            data_source: l.data_source,
            latency_ms: 0,
            trail: entry.trail
              .slice(-TRAIL_CAP)
              .map(([lat, lon, r]) => [lat, lon, r ?? 0]),
          };
        }
        setAircraft(hydrated);
        setAlerts(
          alertsRes.items.map((a) => ({
            id: a.id,
            key: `db-${a.id}`,
            session_id: a.session_id,
            icao24: a.icao24,
            timestamp: a.timestamp,
            risk_score: a.risk_score,
            confidence: a.confidence,
            severity: a.severity,
            attack_type: a.attack_type,
            data_source: a.data_source,
            physics_violations: a.physics_violations,
            shap_drivers: a.shap_drivers,
          }))
        );
      } catch {
        // Session may be brand new with 0 persisted points yet
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [sessionId]);

  useEffect(() => {
    unmountedRef.current = false;

    if (!sessionId) {
      setConnectionState("offline");
      return;
    }

    let retryDelay = 1000;

    const connect = () => {
      if (unmountedRef.current) return;
      setConnectionState("connecting");

      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${proto}//${window.location.host}/ws/stream/${encodeURIComponent(sessionId)}`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (unmountedRef.current) {
          ws.close();
          return;
        }
        retryDelay = 1000;
        setConnectionState("live");
      };

      ws.onmessage = (evt) => {
        try {
          const event = JSON.parse(evt.data) as StreamEvent;
          if (event.type === "session") {
            setSessionStatus(event.status);
            if (event.status === "paused") {
              setConnectionState("paused");
            } else if (event.status === "running") {
              setConnectionState("live");
            } else if (event.status === "stopped" || event.status === "completed" || event.status === "failed") {
              setConnectionState("offline");
            }
          } else if (event.type === "track_update") {
            setUpdatesCount((c) => c + 1);
            setLastLatencyMs(event.latency_ms);
            setAircraft((prev) => {
              const existing = prev[event.icao24];
              const nextTrail: [number, number, number][] = existing
                ? [...existing.trail, [event.latitude, event.longitude, event.risk_score] as [number, number, number]].slice(-TRAIL_CAP)
                : [[event.latitude, event.longitude, event.risk_score]];
              return {
                ...prev,
                [event.icao24]: {
                  icao24: event.icao24,
                  session_id: event.session_id,
                  timestamp: event.timestamp,
                  latitude: event.latitude,
                  longitude: event.longitude,
                  altitude: event.altitude,
                  velocity: event.velocity,
                  heading: event.heading,
                  vertical_rate: event.vertical_rate,
                  risk_score: event.risk_score,
                  confidence: event.confidence,
                  severity: event.severity,
                  attack_type: event.attack_type,
                  data_source: event.data_source,
                  latency_ms: event.latency_ms,
                  trail: nextTrail,
                },
              };
            });
          } else if (event.type === "alert") {
            setAlerts((prev) => {
              const newAlert: LiveAlert = {
                key: `ws-${event.icao24}-${event.timestamp}-${Math.random().toString(36).slice(2, 7)}`,
                session_id: event.session_id,
                icao24: event.icao24,
                timestamp: event.timestamp,
                risk_score: event.risk_score,
                confidence: event.confidence,
                severity: event.severity,
                attack_type: event.attack_type,
                data_source: event.data_source,
                physics_violations: event.physics_violations,
                shap_drivers: event.shap_drivers,
              };
              const merged = [newAlert, ...prev].slice(0, 200);
              return merged.sort((a, b) => {
                if (b.risk_score !== a.risk_score) return b.risk_score - a.risk_score;
                return b.timestamp.localeCompare(a.timestamp);
              });
            });
          }
        } catch {
          // ignore malformed messages
        }
      };

      ws.onerror = () => {
        ws.close();
      };

      ws.onclose = (ev) => {
        if (unmountedRef.current) return;
        // 4404 = unknown session on backend
        if (ev.code === 4404) {
          setConnectionState("offline");
          return;
        }
        setConnectionState("offline");
        reconnectTimerRef.current = window.setTimeout(() => {
          retryDelay = Math.min(retryDelay * 1.5, 8000);
          connect();
        }, retryDelay);
      };
    };

    connect();

    return () => {
      unmountedRef.current = true;
      if (reconnectTimerRef.current !== null) {
        clearTimeout(reconnectTimerRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [sessionId]);

  return {
    connectionState,
    sessionStatus,
    aircraft,
    alerts,
    updatesCount,
    lastLatencyMs,
    clearAirspace,
  };
}
