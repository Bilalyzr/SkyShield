import type { DataSource, Severity } from "../types/skyshield";

export function riskColor(risk: number): string {
  if (risk >= 70) return "#EF4444"; // critical crimson
  if (risk >= 35) return "#F59E0B"; // caution amber
  return "#10B981"; // normal emerald
}

export function riskTailwindText(risk: number): string {
  if (risk >= 70) return "text-red-400";
  if (risk >= 35) return "text-amber-400";
  return "text-emerald-400";
}

export function severityStyle(severity: Severity | null | undefined): {
  bg: string;
  text: string;
  border: string;
  label: string;
} {
  switch ((severity ?? "low").toLowerCase()) {
    case "critical":
      return {
        bg: "bg-red-500/15",
        text: "text-red-400",
        border: "border-red-500/40",
        label: "CRITICAL",
      };
    case "high":
      return {
        bg: "bg-red-500/10",
        text: "text-red-300",
        border: "border-red-500/30",
        label: "HIGH",
      };
    case "medium":
      return {
        bg: "bg-amber-500/15",
        text: "text-amber-400",
        border: "border-amber-500/40",
        label: "ELEVATED",
      };
    default:
      return {
        bg: "bg-emerald-500/10",
        text: "text-emerald-400",
        border: "border-emerald-500/30",
        label: "NOMINAL",
      };
  }
}

export function provenanceMeta(source: DataSource | null | undefined): {
  short: string;
  label: string;
  badgeClass: string;
  dotColor: string;
} {
  switch (source) {
    case "real_recorded":
      return {
        short: "REAL",
        label: "Real Recorded ADS-B",
        badgeClass: "bg-cyan-500/15 text-cyan-300 border-cyan-500/40",
        dotColor: "#06B6D4",
      };
    case "simulated_attack":
      return {
        short: "SIM ATTACK",
        label: "Simulated Attack",
        badgeClass: "bg-red-500/15 text-red-300 border-red-500/40",
        dotColor: "#EF4444",
      };
    case "adversarial_perturbed":
      return {
        short: "ADV PGD",
        label: "Adversarial Perturbed",
        badgeClass: "bg-fuchsia-500/15 text-fuchsia-300 border-fuchsia-500/40",
        dotColor: "#D946EF",
      };
    case "simulated_clean":
    default:
      return {
        short: "SIM CLEAN",
        label: "Simulated Clean",
        badgeClass: "bg-slate-800/80 text-slate-300 border-slate-700",
        dotColor: "#94A3B8",
      };
  }
}

export function formatFlightLevel(altitudeMeters: number | null | undefined): string {
  if (altitudeMeters == null || Number.isNaN(altitudeMeters)) return "FL---";
  const feet = altitudeMeters * 3.28084;
  const fl = Math.max(0, Math.round(feet / 100));
  return `FL${String(fl).padStart(3, "0")}`;
}

export function formatKnots(velocityMps: number | null | undefined): string {
  if (velocityMps == null || Number.isNaN(velocityMps)) return "--- KT";
  const knots = Math.round(velocityMps * 1.94384);
  return `${knots} KT`;
}

export function formatHeading(headingDeg: number | null | undefined): string {
  if (headingDeg == null || Number.isNaN(headingDeg)) return "---°";
  const h = Math.round(((headingDeg % 360) + 360) % 360);
  return `${String(h).padStart(3, "0")}°`;
}

export function formatUtcTime(iso: string | null | undefined): string {
  if (!iso) return "--:--:--Z";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(11, 19) + "Z";
  return d.toISOString().slice(11, 19) + "Z";
}

export function formatAttackFamily(family: string | null | undefined): string {
  if (!family) return "BENIGN";
  switch (family) {
    case "ghost":
      return "GHOST AIRCRAFT";
    case "drift":
      return "GRADUAL DRIFT";
    case "replay":
      return "REPLAY";
    case "icao_spoofing":
      return "ICAO SPOOFING";
    case "pgd":
      return "PGD ADVERSARIAL";
    default:
      return family.toUpperCase();
  }
}
