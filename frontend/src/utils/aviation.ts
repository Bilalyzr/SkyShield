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
  switch ((severity ?? "normal").toLowerCase()) {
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
    case "elevated":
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
        label: "NORMAL",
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
        short: "SIM ATK",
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
        short: "SIM",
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

export function verticalTrendArrow(verticalRateMps: number | null | undefined): string {
  if (verticalRateMps == null || Number.isNaN(verticalRateMps)) return "→";
  if (verticalRateMps > 1.5) return "↑";
  if (verticalRateMps < -1.5) return "↓";
  return "→";
}

export function formatUtcTime(iso: string | null | undefined): string {
  if (!iso) return "--:--:--Z";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(11, 19) + "Z";
  return d.toISOString().slice(11, 19) + "Z";
}

export function formatLatLon(lat: number, lon: number): string {
  const ns = lat >= 0 ? "N" : "S";
  const ew = lon >= 0 ? "E" : "W";
  return `${Math.abs(lat).toFixed(3)}°${ns} ${Math.abs(lon).toFixed(3).padStart(7, "0")}°${ew}`;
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

export const NM_TO_METERS = 1852;

export function destinationPoint(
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

export function bearingAndRangeNm(
  lat1Deg: number,
  lon1Deg: number,
  lat2Deg: number,
  lon2Deg: number
): { bearingDeg: number; rangeNm: number } {
  const R = 6371000;
  const lat1 = (lat1Deg * Math.PI) / 180;
  const lat2 = (lat2Deg * Math.PI) / 180;
  const dLat = lat2 - lat1;
  const dLon = ((lon2Deg - lon1Deg) * Math.PI) / 180;

  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon / 2) ** 2;
  const distM = 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));

  const y = Math.sin(dLon) * Math.cos(lat2);
  const x =
    Math.cos(lat1) * Math.sin(lat2) -
    Math.sin(lat1) * Math.cos(lat2) * Math.cos(dLon);
  const brng = ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;

  return { bearingDeg: brng, rangeNm: distM / NM_TO_METERS };
}

export interface NavigationFix {
  id: string;
  kind: "airport" | "fix";
  lat: number;
  lon: number;
}

export interface AirspaceSector {
  id: string;
  icao: string;
  label: string;
  center: [number, number];
  bounds: [[number, number], [number, number]];
  fixes: NavigationFix[];
  airways: [string, string][];
}

export const AIRSPACE_SECTORS: AirspaceSector[] = [
  {
    id: "london_tma",
    icao: "EGLL",
    label: "LONDON TMA",
    center: [51.47, -0.454],
    bounds: [
      [50.5, -1.5],
      [52.5, 1.0],
    ],
    fixes: [
      { id: "EGLL", kind: "airport", lat: 51.47, lon: -0.454 },
      { id: "EGKK", kind: "airport", lat: 51.153, lon: -0.182 },
      { id: "LAM", kind: "fix", lat: 51.646, lon: 0.151 },
      { id: "BNN", kind: "fix", lat: 51.726, lon: -0.549 },
      { id: "BIG", kind: "fix", lat: 51.331, lon: 0.035 },
      { id: "OCK", kind: "fix", lat: 51.305, lon: -0.447 },
      { id: "DET", kind: "fix", lat: 51.304, lon: 0.597 },
    ],
    airways: [
      ["BNN", "LAM"],
      ["LAM", "DET"],
      ["BNN", "OCK"],
      ["OCK", "BIG"],
      ["BIG", "DET"],
    ],
  },
  {
    id: "frankfurt",
    icao: "EDDF",
    label: "FRANKFURT TMA",
    center: [50.037, 8.562],
    bounds: [
      [49.4, 7.0],
      [51.4, 10.5],
    ],
    fixes: [
      { id: "EDDF", kind: "airport", lat: 50.037, lon: 8.562 },
      { id: "TAU", kind: "fix", lat: 50.251, lon: 8.162 },
      { id: "GED", kind: "fix", lat: 50.411, lon: 9.249 },
      { id: "PSA", kind: "fix", lat: 49.862, lon: 9.348 },
      { id: "RID", kind: "fix", lat: 49.781, lon: 8.541 },
    ],
    airways: [
      ["TAU", "GED"],
      ["GED", "PSA"],
      ["PSA", "RID"],
      ["RID", "TAU"],
    ],
  },
  {
    id: "new_york",
    icao: "KJFK",
    label: "NEW YORK TRACON",
    center: [40.641, -73.778],
    bounds: [
      [40.0, -75.0],
      [41.8, -72.8],
    ],
    fixes: [
      { id: "KJFK", kind: "airport", lat: 40.641, lon: -73.778 },
      { id: "KEWR", kind: "airport", lat: 40.689, lon: -74.174 },
      { id: "CAMRN", kind: "fix", lat: 40.017, lon: -73.861 },
      { id: "LENDY", kind: "fix", lat: 40.914, lon: -74.596 },
      { id: "IGN", kind: "fix", lat: 41.665, lon: -73.822 },
      { id: "DPK", kind: "fix", lat: 40.791, lon: -73.303 },
    ],
    airways: [
      ["LENDY", "IGN"],
      ["IGN", "DPK"],
      ["DPK", "CAMRN"],
      ["CAMRN", "LENDY"],
    ],
  },
  {
    id: "dubai",
    icao: "OMDB",
    label: "DUBAI TMA",
    center: [25.253, 55.365],
    bounds: [
      [24.2, 53.5],
      [26.2, 56.5],
    ],
    fixes: [
      { id: "OMDB", kind: "airport", lat: 25.253, lon: 55.365 },
      { id: "OMDW", kind: "airport", lat: 24.896, lon: 55.161 },
      { id: "DESDI", kind: "fix", lat: 25.568, lon: 54.442 },
      { id: "BUBIN", kind: "fix", lat: 24.982, lon: 56.112 },
      { id: "DARAX", kind: "fix", lat: 24.513, lon: 54.821 },
    ],
    airways: [
      ["DESDI", "BUBIN"],
      ["BUBIN", "DARAX"],
      ["DARAX", "DESDI"],
    ],
  },
  {
    id: "singapore",
    icao: "WSSS",
    label: "SINGAPORE FIR",
    center: [1.364, 103.991],
    bounds: [
      [0.8, 102.5],
      [2.8, 105.0],
    ],
    fixes: [
      { id: "WSSS", kind: "airport", lat: 1.364, lon: 103.991 },
      { id: "VMR", kind: "fix", lat: 2.387, lon: 103.872 },
      { id: "TOMAN", kind: "fix", lat: 1.374, lon: 104.581 },
      { id: "PU", kind: "fix", lat: 1.425, lon: 103.938 },
      { id: "SJ", kind: "fix", lat: 1.224, lon: 103.854 },
    ],
    airways: [
      ["VMR", "TOMAN"],
      ["TOMAN", "SJ"],
      ["SJ", "PU"],
      ["PU", "VMR"],
    ],
  },
];

export function findSectorForPoint(lat: number, lon: number): AirspaceSector | null {
  return (
    AIRSPACE_SECTORS.find(
      (s) =>
        lat >= s.bounds[0][0] &&
        lat <= s.bounds[1][0] &&
        lon >= s.bounds[0][1] &&
        lon <= s.bounds[1][1]
    ) ?? null
  );
}
