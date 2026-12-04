import React from "react";
import type { DataSource } from "../types/skyshield";
import { provenanceMeta } from "../utils/aviation";

interface Props {
  source: DataSource | null | undefined;
  compact?: boolean;
}

export const ProvenanceBadge: React.FC<Props> = ({ source, compact = false }) => {
  const meta = provenanceMeta(source);
  return (
    <span
      title={meta.label}
      className={`inline-flex items-center gap-1.5 rounded-sm border px-1.5 py-0.5 font-mono text-[9.5px] font-semibold tracking-wider uppercase ${meta.badgeClass}`}
    >
      <span
        className="h-1.5 w-1.5 rounded-full"
        style={{ backgroundColor: meta.dotColor }}
      />
      {compact ? meta.short : meta.label}
    </span>
  );
};
