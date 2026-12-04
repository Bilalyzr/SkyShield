export type DataSource =
  | "real_recorded"
  | "simulated_clean"
  | "simulated_attack"
  | "adversarial_perturbed"
  | string;

export type Severity = "normal" | "elevated" | "critical" | "low" | "medium" | "high" | string;

export type AttackFamily = "ghost" | "drift" | "replay" | "icao_spoofing" | "pgd";

export type ReplayStatus = "running" | "paused" | "stopped" | "completed" | "failed" | "idle";

export interface HealthResponse {
  status: string;
  banner: string;
  version: string;
  models_loaded: boolean;
  models: string[];
  latency: {
    available?: boolean;
    updates?: number;
    mean_ms?: number;
    max_ms?: number;
    budget_ms?: number;
    detail?: string;
  } | null;
  database: string;
}

export interface ReplaySessionInfo {
  session_id: string;
  source: string;
  status: ReplayStatus;
  speed: number;
  created_utc: string;
  started_utc: string | null;
  stopped_utc: string | null;
  updates_sent: number;
  alerts_raised: number;
  attacks_injected: number;
  note: string | null;
}

export interface TrackPoint {
  session_id: string;
  icao24: string;
  timestamp: string;
  latitude: number;
  longitude: number;
  altitude: number | null;
  velocity: number | null;
  heading: number | null;
  vertical_rate: number | null;
  risk_score: number | null;
  confidence: number | null;
  severity: Severity | null;
  attack_type: string;
  data_source: DataSource;
  is_alert: boolean;
  ml_score: number | null;
  physics_risk: number | null;
  physics_rules: string[];
  cross_source: number | null;
  family_confidence: number | null;
}

export interface ShapDriver {
  feature?: string;
  description: string;
  value: number;
}

export interface AlertRecord {
  id: number;
  session_id: string;
  icao24: string;
  timestamp: string;
  risk_score: number;
  confidence: number;
  severity: Severity;
  attack_type: string;
  data_source: DataSource;
  created_utc: string;
  physics_violations: string[];
  shap_drivers: ShapDriver[];
}

export interface AlertsResponse {
  banner: string;
  total: number;
  limit: number;
  offset: number;
  items: AlertRecord[];
}

export interface AlertExplainResponse {
  banner: string;
  alert: Omit<AlertRecord, "created_utc" | "physics_violations" | "shap_drivers">;
  physics_violations: string[];
  shap_drivers: ShapDriver[];
  top_driver: string | null;
  cross_source_residual?: {
    score: number;
    interpretation: string;
    unit: string;
  };
}

export interface InspectorResponse {
  banner: string;
  icao24: string;
  session_id: string;
  risk_score: number;
  confidence: number;
  severity: Severity;
  attack_type: string;
  data_source: DataSource;
  family_confidence: number | null;
  provenance_seen: DataSource[];
  fusion: {
    ml_anomaly: number;
    physics: number;
    cross_source: number;
  };
  physics_violations: string[];
  shap_drivers: ShapDriver[];
  alert: AlertRecord | null;
  alert_timestamp: string | null;
  timeline: TrackPoint[];
}

export interface TracksResponse {
  banner: string;
  session_id: string | null;
  tracks: Record<
    string,
    {
      latest: TrackPoint;
      trail: [number, number, number | null][];
    }
  >;
}

export interface AttackRequest {
  session_id: string;
  family: AttackFamily;
  target?: string | null;
  messages?: number;
}

export interface AttackResponse {
  banner: string;
  injected: boolean;
  attack: {
    family: string;
    icao24: string;
    victim: string;
    donor?: string;
    messages: number;
    total_drift_m?: number;
    epsilon?: number;
    velocity_shift_mps?: number;
    vertical_shift_mps?: number;
    heading_shift_deg?: number;
  };
}

export interface ReplayStartRequest {
  speed?: number;
  update_every?: number;
  max_tracks?: number;
  max_messages_per_track?: number;
  seed?: number;
}

export interface TrackUpdateEvent {
  type: "track_update";
  banner: string;
  session_id: string;
  icao24: string;
  timestamp: string;
  latitude: number;
  longitude: number;
  altitude: number | null;
  velocity: number | null;
  heading: number | null;
  vertical_rate: number | null;
  risk_score: number;
  confidence: number;
  severity: Severity;
  attack_type: string;
  data_source: DataSource;
  latency_ms: number;
}

export interface AlertStreamEvent {
  type: "alert";
  banner: string;
  session_id: string;
  icao24: string;
  timestamp: string;
  risk_score: number;
  confidence: number;
  severity: Severity;
  attack_type: string;
  data_source: DataSource;
  physics_violations: string[];
  shap_drivers: ShapDriver[];
}

export interface SessionStreamEvent {
  type: "session";
  banner: string;
  session_id: string;
  status: ReplayStatus;
  updates_sent?: number;
  alerts_raised?: number;
}

export interface ErrorStreamEvent {
  type: "error";
  banner: string;
  detail: string;
}

export type StreamEvent =
  | TrackUpdateEvent
  | AlertStreamEvent
  | SessionStreamEvent
  | ErrorStreamEvent;

export interface AggregateMetric {
  mean: number | null;
  std?: number | null;
  per_seed?: number[];
}

export interface ExperimentMetricsResponse {
  banner: string;
  available: boolean;
  detail?: string;
  export?: {
    banner: string;
    generated_utc: string;
    seeds: number[];
    settings?: Record<string, unknown>;
    environment?: Record<string, string>;
    fusion?: Record<string, number>;
    experiments: {
      E1?: Record<string, Record<string, AggregateMetric | number>>;
      E2?: Record<string, Record<string, unknown>>;
      E3?: Record<string, Record<string, AggregateMetric | number>>;
      E4?: Record<string, Record<string, AggregateMetric | number>>;
      E5?: Record<string, Record<string, AggregateMetric | number>>;
      E6?: Record<string, Record<string, AggregateMetric | number>>;
      E7?: Record<string, {
        poisoned?: Record<string, AggregateMetric | number>;
        sanitized?: Record<string, AggregateMetric | number>;
        clean_baseline?: AggregateMetric | number;
      }>;
      E8?: {
        per_update_latency_ms?: AggregateMetric;
        budget_ms?: AggregateMetric;
        throughput_tracks_per_s?: AggregateMetric;
        peak_ram_mb?: AggregateMetric;
        cpu_utilization_percent?: AggregateMetric;
      };
      E9?: {
        shap_attack_mechanic_agreement?: AggregateMetric;
      };
    };
  };
}

export interface LiveAircraft {
  icao24: string;
  session_id: string;
  timestamp: string;
  latitude: number;
  longitude: number;
  altitude: number | null;
  velocity: number | null;
  heading: number | null;
  vertical_rate: number | null;
  risk_score: number;
  confidence: number;
  severity: Severity;
  attack_type: string;
  data_source: DataSource;
  latency_ms: number;
  trail: [number, number, number][];
}

export interface LiveAlert {
  id?: number;
  key: string;
  session_id: string;
  icao24: string;
  timestamp: string;
  risk_score: number;
  confidence: number;
  severity: Severity;
  attack_type: string;
  data_source: DataSource;
  physics_violations: string[];
  shap_drivers: ShapDriver[];
}
