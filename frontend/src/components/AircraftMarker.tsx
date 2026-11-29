import React, { useEffect, useMemo, useRef } from "react";
import L from "leaflet";
import { Marker } from "react-leaflet";
import type { LiveAircraft } from "../types/skyshield";
import {
  formatFlightLevel,
  formatKnots,
  provenanceMeta,
  riskColor,
} from "../utils/aviation";

interface AircraftMarkerProps {
  aircraft: LiveAircraft;
  isSelected: boolean;
  showLabels: boolean;
  onSelect: (icao24: string) => void;
}

/**
 * Renders a single aircraft marker whose Leaflet icon DOM is created once per
 * ICAO24 and updated imperatively on WebSocket telemetry frames. This avoids
 * icon teardown/recreation flicker and keeps CSS pulse animations smooth.
 */
export const AircraftMarker: React.FC<AircraftMarkerProps> = React.memo(
  ({ aircraft, isSelected, showLabels, onSelect }) => {
    const markerRef = useRef<L.Marker | null>(null);
    const initialPosRef = useRef<[number, number]>([
      aircraft.latitude,
      aircraft.longitude,
    ]);

    const icon = useMemo(() => {
      const html = `
        <div class="sky-marker-root" style="position:relative;width:28px;height:28px;color:#10B981;">
          <div class="sky-radar-ring" style="display:none;color:#10B981;"></div>
          <div class="sky-selected-reticle" style="display:none;"></div>
          <svg class="sky-plane-svg" viewBox="0 0 24 24" width="24" height="24" style="position:absolute;top:2px;left:2px;transform:rotate(0deg);transition:transform 180ms linear;">
            <path class="sky-plane-path" fill="#10B981" stroke="#060A13" stroke-width="1" d="M21 16v-2l-8-5V3.5c0-.83-.67-1.5-1.5-1.5S10 2.67 10 3.5V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5l8 2.5z"/>
          </svg>
          <div class="sky-data-block" style="display:none;border-left-color:#10B981;">
            <div style="display:flex;align-items:center;gap:4px;">
              <span class="sky-lbl-icao" style="font-weight:700;color:#f8fafc;"></span>
              <span class="sky-lbl-prov" style="font-size:8px;"></span>
            </div>
            <div class="sky-lbl-tel" style="color:#94a3b8;"></div>
          </div>
        </div>
      `;
      return L.divIcon({
        className: "sky-aircraft-icon",
        html,
        iconSize: [28, 28],
        iconAnchor: [14, 14],
      });
    }, [aircraft.icao24]);

    useEffect(() => {
      const marker = markerRef.current;
      if (!marker) return;

      // Update geographic position in place without recreating icon or resetting map view
      marker.setLatLng([aircraft.latitude, aircraft.longitude]);

      const el = marker.getElement();
      if (!el) return;

      const color = riskColor(aircraft.risk_score);
      const heading = aircraft.heading ?? 0;
      const isFlagged =
        aircraft.risk_score >= 35 ||
        aircraft.data_source === "simulated_attack" ||
        aircraft.data_source === "adversarial_perturbed";
      const prov = provenanceMeta(aircraft.data_source);

      const root = el.querySelector(".sky-marker-root") as HTMLElement | null;
      if (root) root.style.color = color;

      const ring = el.querySelector(".sky-radar-ring") as HTMLElement | null;
      if (ring) {
        ring.style.display = isFlagged ? "block" : "none";
        ring.style.color = color;
      }

      const reticle = el.querySelector(".sky-selected-reticle") as HTMLElement | null;
      if (reticle) {
        reticle.style.display = isSelected ? "block" : "none";
      }

      const svg = el.querySelector(".sky-plane-svg") as SVGElement | null;
      if (svg) {
        svg.style.transform = `rotate(${heading}deg)`;
        svg.style.filter = `drop-shadow(0 0 6px ${color}88)`;
      }

      const path = el.querySelector(".sky-plane-path") as SVGPathElement | null;
      if (path) {
        path.setAttribute("fill", color);
      }

      const dataBlock = el.querySelector(".sky-data-block") as HTMLElement | null;
      if (dataBlock) {
        dataBlock.style.display = showLabels ? "block" : "none";
        dataBlock.style.borderLeftColor = color;
      }

      const icaoEl = el.querySelector(".sky-lbl-icao");
      if (icaoEl) icaoEl.textContent = aircraft.icao24.toUpperCase();

      const provEl = el.querySelector(".sky-lbl-prov") as HTMLElement | null;
      if (provEl) {
        provEl.textContent = prov.short;
        provEl.style.color = prov.dotColor;
      }

      const telEl = el.querySelector(".sky-lbl-tel");
      if (telEl) {
        telEl.textContent = `${formatFlightLevel(aircraft.altitude)} · ${formatKnots(
          aircraft.velocity
        )}`;
      }

      marker.setZIndexOffset(isSelected ? 1000 : isFlagged ? 500 : 0);
    }, [
      aircraft.latitude,
      aircraft.longitude,
      aircraft.heading,
      aircraft.risk_score,
      aircraft.altitude,
      aircraft.velocity,
      aircraft.data_source,
      aircraft.icao24,
      isSelected,
      showLabels,
    ]);

    return (
      <Marker
        ref={markerRef}
        position={initialPosRef.current}
        icon={icon}
        eventHandlers={{
          click: () => onSelect(aircraft.icao24),
        }}
      />
    );
  }
);

AircraftMarker.displayName = "AircraftMarker";
