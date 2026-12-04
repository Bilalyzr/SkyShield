import React, { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import { InspectorDrawer } from "./components/InspectorDrawer";
import { RadarView } from "./components/RadarView";
import { RobustnessLabView } from "./components/RobustnessLabView";
import { ThreatLogView } from "./components/ThreatLogView";
import { TopCommandBar, type ActiveView } from "./components/TopCommandBar";
import { useAirspaceStream } from "./hooks/useAirspaceStream";

export const App: React.FC = () => {
  const [activeView, setActiveView] = useState<ActiveView>("radar");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [speed, setSpeed] = useState<number>(5);
  const [backendOnline, setBackendOnline] = useState<boolean>(true);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [startingReplay, setStartingReplay] = useState<boolean>(false);
  const [followSelected, setFollowSelected] = useState<boolean>(false);

  const [inspectorTarget, setInspectorTarget] = useState<{
    icao24: string;
    sessionId: string | null;
    alertId?: number | null;
  } | null>(null);

  const stream = useAirspaceStream(sessionId);

  const checkHealthAndAdopt = useCallback(async () => {
    try {
      await api.health();
      setBackendOnline(true);
      setBackendError(null);
      const res = await api.listSessions();
      const active = res.items.find(
        (s) => s.status === "running" || s.status === "paused"
      );
      if (active) {
        setSessionId((prev) => prev ?? active.session_id);
        setSpeed(active.speed || 5);
      }
    } catch (err) {
      setBackendOnline(false);
      setBackendError(
        err instanceof Error
          ? `Backend unreachable (${err.message})`
          : "Cannot connect to SkyShield FastAPI backend."
      );
    }
  }, []);

  useEffect(() => {
    checkHealthAndAdopt();
    const poll = window.setInterval(checkHealthAndAdopt, 15000);
    return () => clearInterval(poll);
  }, [checkHealthAndAdopt]);

  const handleStartReplay = useCallback(
    async (requestedSpeed: number) => {
      setStartingReplay(true);
      try {
        stream.clearAirspace();
        const info = await api.startReplay({
          speed: requestedSpeed,
          update_every: 5,
          max_tracks: 8,
          max_messages_per_track: 400,
        });
        setSessionId(info.session_id);
        setSpeed(info.speed || requestedSpeed);
        setBackendOnline(true);
        setBackendError(null);
      } finally {
        setStartingReplay(false);
      }
    },
    [stream]
  );

  const handlePauseReplay = useCallback(async () => {
    if (!sessionId) return;
    await api.pauseReplay(sessionId);
  }, [sessionId]);

  const handleResumeReplay = useCallback(async () => {
    if (!sessionId) return;
    await api.resumeReplay(sessionId);
  }, [sessionId]);

  const handleStopReplay = useCallback(async () => {
    if (!sessionId) return;
    await api.stopReplay(sessionId);
  }, [sessionId]);

  const handleChangeSpeed = useCallback(
    async (newSpeed: number) => {
      setSpeed(newSpeed);
      if (
        sessionId &&
        (stream.sessionStatus === "running" || stream.sessionStatus === "paused")
      ) {
        await api.setReplaySpeed(sessionId, newSpeed);
      }
    },
    [sessionId, stream.sessionStatus]
  );

  const handleSelectAircraft = useCallback(
    (icao24: string, alertId?: number | null) => {
      setInspectorTarget({
        icao24,
        sessionId,
        alertId: alertId ?? null,
      });
    },
    [sessionId]
  );

  const handleInspectFromLog = useCallback(
    (icao24: string, alertSessionId: string, alertId: number) => {
      setInspectorTarget({
        icao24,
        sessionId: alertSessionId,
        alertId,
      });
    },
    []
  );

  const handleCloseInspector = useCallback(() => {
    setInspectorTarget(null);
    setFollowSelected(false);
  }, []);

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#040810] text-slate-100">
      <TopCommandBar
        activeView={activeView}
        onSelectView={setActiveView}
        connectionState={stream.connectionState}
        alertCount={stream.alerts.length}
      />

      {activeView === "radar" && (
        <RadarView
          sessionId={sessionId}
          sessionStatus={stream.sessionStatus}
          backendOnline={backendOnline}
          backendError={backendError}
          startingReplay={startingReplay}
          onRetryHealth={checkHealthAndAdopt}
          aircraft={stream.aircraft}
          alerts={stream.alerts}
          lastLatencyMs={stream.lastLatencyMs}
          selectedIcao={inspectorTarget?.icao24 ?? null}
          followSelected={followSelected}
          onDisengageFollow={() => setFollowSelected(false)}
          onSelectAircraft={handleSelectAircraft}
          onStartReplay={handleStartReplay}
          onPauseReplay={handlePauseReplay}
          onResumeReplay={handleResumeReplay}
          onStopReplay={handleStopReplay}
          onChangeSpeed={handleChangeSpeed}
          speed={speed}
        />
      )}

      {activeView === "alerts" && (
        <ThreatLogView onInspectAlert={handleInspectFromLog} />
      )}

      {activeView === "lab" && <RobustnessLabView />}

      <InspectorDrawer
        icao24={inspectorTarget?.icao24 ?? null}
        sessionId={inspectorTarget?.sessionId ?? sessionId}
        alertId={inspectorTarget?.alertId}
        liveAircraft={
          inspectorTarget?.icao24
            ? stream.aircraft[inspectorTarget.icao24]
            : undefined
        }
        followSelected={followSelected}
        onToggleFollow={() => setFollowSelected((v) => !v)}
        onClose={handleCloseInspector}
      />
    </div>
  );
};

export default App;
