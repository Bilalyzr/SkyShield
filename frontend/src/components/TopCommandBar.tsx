import React, { useEffect, useState } from "react";
import { Activity, FlaskConical, Radar, ShieldAlert } from "lucide-react";
import type { ConnectionState } from "../hooks/useAirspaceStream";

export type ActiveView = "radar" | "alerts" | "lab";

interface TopCommandBarProps {
  activeView: ActiveView;
  onSelectView: (view: ActiveView) => void;
  connectionState: ConnectionState;
  alertCount: number;
}

export const TopCommandBar: React.FC<TopCommandBarProps> = ({
  activeView,
  onSelectView,
  connectionState,
  alertCount,
}) => {
  const [zuluTime, setZuluTime] = useState<string>(() =>
    new Date().toISOString().slice(11, 19)
  );

  useEffect(() => {
    const id = window.setInterval(() => {
      setZuluTime(new Date().toISOString().slice(11, 19));
    }, 1000);
    return () => clearInterval(id);
  }, []);

  const statusConfig = {
    live: {
      dot: "bg-emerald-400 shadow-[0_0_8px_#10B981]",
      pulse: "animate-ping bg-emerald-400",
      text: "LIVE STREAM",
      textClass: "text-emerald-400",
    },
    connecting: {
      dot: "bg-cyan-400",
      pulse: "animate-ping bg-cyan-400",
      text: "CONNECTING",
      textClass: "text-cyan-400",
    },
    paused: {
      dot: "bg-amber-400",
      pulse: "",
      text: "PAUSED",
      textClass: "text-amber-400",
    },
    offline: {
      dot: "bg-slate-500",
      pulse: "",
      text: "OFFLINE",
      textClass: "text-slate-400",
    },
  }[connectionState];

  const navItems: { id: ActiveView; label: string; icon: React.ReactNode; badge?: number }[] = [
    {
      id: "radar",
      label: "1. Airspace Radar",
      icon: <Radar className="h-3.5 w-3.5" />,
    },
    {
      id: "alerts",
      label: "2. Threat & Alert Log",
      icon: <ShieldAlert className="h-3.5 w-3.5" />,
      badge: alertCount > 0 ? alertCount : undefined,
    },
    {
      id: "lab",
      label: "3. Robustness Lab (E1–E9)",
      icon: <FlaskConical className="h-3.5 w-3.5" />,
    },
  ];

  return (
    <header className="relative z-40 flex h-12 shrink-0 items-center justify-between border-b border-slate-800/90 bg-slate-950/95 px-4 backdrop-blur-md">
      {/* Left: Brand + Connection Status */}
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-7 w-7 items-center justify-center rounded border border-cyan-500/40 bg-cyan-500/10 text-cyan-400 shadow-[0_0_12px_rgba(6,182,212,0.18)]">
            <Activity className="h-4 w-4" />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="font-semibold tracking-wider text-slate-100 text-sm">
              SKYSHIELD
            </span>
            <span className="hidden font-mono text-[10px] tracking-widest text-cyan-400/80 sm:inline">
              ATC·SOC
            </span>
          </div>
        </div>

        <div className="h-4 w-px bg-slate-800" />

        <div className="flex items-center gap-2 rounded border border-slate-800 bg-slate-900/70 px-2.5 py-1">
          <span className="relative flex h-2 w-2">
            {statusConfig.pulse && (
              <span
                className={`absolute inline-flex h-full w-full rounded-full opacity-75 ${statusConfig.pulse}`}
              />
            )}
            <span className={`relative inline-flex h-2 w-2 rounded-full ${statusConfig.dot}`} />
          </span>
          <span className={`font-mono text-[11px] font-semibold tracking-wider ${statusConfig.textClass}`}>
            {statusConfig.text}
          </span>
        </div>
      </div>

      {/* Center: View Switcher */}
      <nav className="flex items-center gap-1 rounded-md border border-slate-800/80 bg-slate-900/60 p-0.5">
        {navItems.map((item) => {
          const active = activeView === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onSelectView(item.id)}
              className={`flex items-center gap-1.5 rounded px-3 py-1 text-xs font-medium transition-all ${
                active
                  ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/40 shadow-[0_0_10px_rgba(6,182,212,0.15)]"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent"
              }`}
            >
              {item.icon}
              <span className="hidden md:inline">{item.label}</span>
              {item.badge != null && (
                <span className="ml-0.5 rounded-full bg-red-500/20 px-1.5 py-0.2 font-mono text-[10px] text-red-300 tabular-nums">
                  {item.badge}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Right: Safety Pill + ZULU Clock */}
      <div className="flex items-center gap-3">
        <span className="hidden xl:inline-flex items-center rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 font-mono text-[10px] font-medium tracking-wider text-amber-300/90">
          RESEARCH PROTOTYPE · NON-OPERATIONAL · SIMULATION ONLY
        </span>
        <div className="flex items-center gap-1.5 rounded border border-slate-800 bg-slate-900/70 px-2.5 py-1 font-mono text-xs text-slate-200 tabular-nums">
          <span className="text-[10px] text-slate-500">ZULU</span>
          <span className="font-semibold text-cyan-300">{zuluTime}Z</span>
        </div>
      </div>
    </header>
  );
};
