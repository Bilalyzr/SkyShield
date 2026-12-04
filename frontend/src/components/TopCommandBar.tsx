import React, { useEffect, useState } from "react";
import { FlaskConical, Radar, ShieldAlert } from "lucide-react";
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
  const [nowIso, setNowIso] = useState<string>(() => new Date().toISOString());

  useEffect(() => {
    const id = window.setInterval(() => {
      setNowIso(new Date().toISOString());
    }, 1000);
    return () => clearInterval(id);
  }, []);

  const zuluDate = nowIso.slice(0, 10);
  const zuluTime = nowIso.slice(11, 19);

  const statusConfig = {
    live: {
      dot: "bg-emerald-400 shadow-[0_0_8px_#10B981]",
      pulse: "animate-ping bg-emerald-400",
      text: "DATALINK LIVE",
      textClass: "text-emerald-400",
    },
    connecting: {
      dot: "bg-cyan-400",
      pulse: "animate-ping bg-cyan-400",
      text: "SYNCING",
      textClass: "text-cyan-400",
    },
    paused: {
      dot: "bg-amber-400",
      pulse: "",
      text: "HOLD / PAUSED",
      textClass: "text-amber-400",
    },
    offline: {
      dot: "bg-slate-500",
      pulse: "",
      text: "STANDBY",
      textClass: "text-slate-400",
    },
  }[connectionState];

  const navItems: { id: ActiveView; label: string; code: string; icon: React.ReactNode; badge?: number }[] = [
    {
      id: "radar",
      code: "01",
      label: "RADAR SCOPE",
      icon: <Radar className="h-3.5 w-3.5" />,
    },
    {
      id: "alerts",
      code: "02",
      label: "THREAT LOG",
      icon: <ShieldAlert className="h-3.5 w-3.5" />,
      badge: alertCount > 0 ? alertCount : undefined,
    },
    {
      id: "lab",
      code: "03",
      label: "ROBUSTNESS LAB",
      icon: <FlaskConical className="h-3.5 w-3.5" />,
    },
  ];

  return (
    <header className="relative z-40 flex h-12 shrink-0 items-center justify-between gap-2 border-b border-cyan-500/20 bg-[#050A14]/95 px-3.5 backdrop-blur-md">
      {/* Left: Avionics Brand + Datalink Status */}
      <div className="flex shrink-0 items-center gap-3">
        <div className="flex items-center gap-2">
          <div className="relative flex h-7 w-7 shrink-0 items-center justify-center rounded-sm border border-cyan-400/45 bg-cyan-500/10 text-cyan-300 shadow-[0_0_14px_rgba(34,211,238,0.2)]">
            <Radar className="h-4 w-4" />
          </div>
          <div className="flex items-baseline gap-2 whitespace-nowrap">
            <span className="font-display text-sm font-bold tracking-[0.16em] text-slate-100">
              SKYSHIELD
            </span>
            <span className="hidden font-mono text-[10px] tracking-[0.2em] text-cyan-400/80 sm:inline">
              STARS·SOC
            </span>
          </div>
        </div>

        <div className="h-4 w-px bg-cyan-500/20" />

        <div className="flex shrink-0 items-center gap-2 whitespace-nowrap rounded-sm border border-slate-800 bg-[#070D18] px-2.5 py-1">
          <span className="relative flex h-2 w-2 shrink-0">
            {statusConfig.pulse && (
              <span
                className={`absolute inline-flex h-full w-full rounded-full opacity-75 ${statusConfig.pulse}`}
              />
            )}
            <span className={`relative inline-flex h-2 w-2 rounded-full ${statusConfig.dot}`} />
          </span>
          <span className={`font-mono text-[10px] font-semibold tracking-widest ${statusConfig.textClass}`}>
            {statusConfig.text}
          </span>
        </div>
      </div>

      {/* Center: Tactical Station Switcher */}
      <nav className="flex shrink-0 items-center gap-1 rounded-sm border border-cyan-500/15 bg-[#070D18] p-0.5">
        {navItems.map((item) => {
          const active = activeView === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onSelectView(item.id)}
              className={`flex items-center gap-1.5 whitespace-nowrap rounded-sm px-2.5 py-1 font-mono text-[11px] font-medium tracking-wider transition-all ${
                active
                  ? "border border-cyan-400/50 bg-cyan-500/15 text-cyan-200 shadow-[0_0_12px_rgba(6,182,212,0.18)]"
                  : "border border-transparent text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <span className="text-[9px] text-cyan-500/70">{item.code}</span>
              {item.icon}
              <span className="hidden lg:inline">{item.label}</span>
              {item.badge != null && (
                <span className="ml-0.5 rounded-sm bg-red-500/20 px-1.5 py-0.2 font-mono text-[10px] text-red-300 tabular-nums">
                  {item.badge}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Right: Mandatory Safety Pill + UTC Date & Zulu Clock */}
      <div className="flex shrink-0 items-center gap-2">
        <span className="hidden xl:inline-flex whitespace-nowrap items-center rounded-sm border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 font-mono text-[9.5px] font-semibold tracking-wider text-amber-300/95">
          RESEARCH PROTOTYPE · NON-OPERATIONAL · SIMULATION ONLY
        </span>
        <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-sm border border-slate-800 bg-[#070D18] px-2.5 py-1 font-mono text-[11px] text-slate-200 tabular-nums">
          <span className="hidden 2xl:inline text-[10px] text-slate-500">{zuluDate}</span>
          <span className="text-[10px] text-slate-500">ZULU</span>
          <span className="font-semibold text-cyan-300">{zuluTime}Z</span>
        </div>
      </div>
    </header>
  );
};
