import type {
  AlertExplainResponse,
  AlertsResponse,
  AttackRequest,
  AttackResponse,
  ExperimentMetricsResponse,
  HealthResponse,
  InspectorResponse,
  ReplaySessionInfo,
  ReplayStartRequest,
  TracksResponse,
} from "../types/skyshield";

const API_BASE = "/api/v1";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // ignore non-json error body
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  listSessions: () =>
    request<{ banner: string; items: ReplaySessionInfo[] }>("/replay/sessions"),

  startReplay: (payload: ReplayStartRequest = {}) =>
    request<ReplaySessionInfo>("/replay/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  stopReplay: (session_id: string) =>
    request<ReplaySessionInfo>("/replay/stop", {
      method: "POST",
      body: JSON.stringify({ session_id }),
    }),

  pauseReplay: (session_id: string) =>
    request<ReplaySessionInfo>("/replay/pause", {
      method: "POST",
      body: JSON.stringify({ session_id }),
    }),

  resumeReplay: (session_id: string) =>
    request<ReplaySessionInfo>("/replay/resume", {
      method: "POST",
      body: JSON.stringify({ session_id }),
    }),

  setReplaySpeed: (session_id: string, speed: number) =>
    request<ReplaySessionInfo>("/replay/speed", {
      method: "POST",
      body: JSON.stringify({ session_id, speed }),
    }),

  getAttackable: (session_id: string) =>
    request<{ banner: string; session_id: string; items: Record<string, number> }>(
      `/replay/attackable?session_id=${encodeURIComponent(session_id)}`
    ),

  getTracks: (session_id: string) =>
    request<TracksResponse>(`/tracks?session_id=${encodeURIComponent(session_id)}`),

  getInspector: (icao24: string, session_id?: string | null, alert_id?: number | null) => {
    const params = new URLSearchParams();
    if (session_id) params.set("session_id", session_id);
    if (alert_id != null) params.set("alert_id", String(alert_id));
    const qs = params.toString();
    return request<InspectorResponse>(
      `/inspector/${encodeURIComponent(icao24)}${qs ? `?${qs}` : ""}`
    );
  },

  getAlerts: (filters?: {
    severity?: string;
    attack_type?: string;
    data_source?: string;
    session_id?: string;
    limit?: number;
    offset?: number;
  }) => {
    const params = new URLSearchParams();
    if (filters?.severity) params.set("severity", filters.severity);
    if (filters?.attack_type) params.set("attack_type", filters.attack_type);
    if (filters?.data_source) params.set("data_source", filters.data_source);
    if (filters?.session_id) params.set("session_id", filters.session_id);
    if (filters?.limit != null) params.set("limit", String(filters.limit));
    if (filters?.offset != null) params.set("offset", String(filters.offset));
    const qs = params.toString();
    return request<AlertsResponse>(`/alerts${qs ? `?${qs}` : ""}`);
  },

  explainAlert: (alert_id: number) =>
    request<AlertExplainResponse>(`/alerts/${alert_id}/explain`),

  injectAttack: (payload: AttackRequest) =>
    request<AttackResponse>("/simulate/attack", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getExperimentMetrics: () =>
    request<ExperimentMetricsResponse>("/experiments/metrics"),
};
