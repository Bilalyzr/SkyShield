"""SQLAlchemy ORM schema: replay sessions, track points and alerts.

Timestamps are stored as ISO-8601 UTC strings: SQLite has no datetime type,
and strings round-trip exactly what the pipeline produced.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from ml_pipeline import config


class Base(DeclarativeBase):
    pass


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


#: Risk-score bands of the operator severity scale (aligned with frontend <35 / 35-69 / >=70).
SEVERITY_BANDS: tuple[tuple[float, str], ...] = (
    (70.0, "critical"),  # >=70 -> crimson in RadarView
    (35.0, "elevated"),  # 35-69 -> amber in RadarView
    (0.0, "normal"),     # <35 -> emerald in RadarView
)


def severity_for_risk(risk_score: float) -> str:
    """Severity name of a 0-100 risk score."""
    for threshold, name in SEVERITY_BANDS:
        if risk_score >= threshold:
            return name
    return "normal"


class ReplaySession(Base):
    """One replay run: its source, pacing and lifetime counters."""

    __tablename__ = "replay_session"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    source: Mapped[str] = mapped_column(String(256), default="sample")
    status: Mapped[str] = mapped_column(String(16), default="running")  # running | stopped | completed
    speed: Mapped[float] = mapped_column(Float, default=0.0)
    created_utc: Mapped[str] = mapped_column(String(40), default=utc_now_iso)
    started_utc: Mapped[str | None] = mapped_column(String(40), nullable=True)
    stopped_utc: Mapped[str | None] = mapped_column(String(40), nullable=True)
    updates_sent: Mapped[int] = mapped_column(Integer, default=0)
    alerts_raised: Mapped[int] = mapped_column(Integer, default=0)
    attacks_injected: Mapped[int] = mapped_column(Integer, default=0)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)

    def as_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "source": self.source,
            "status": self.status,
            "speed": self.speed,
            "created_utc": self.created_utc,
            "started_utc": self.started_utc,
            "stopped_utc": self.stopped_utc,
            "updates_sent": self.updates_sent,
            "alerts_raised": self.alerts_raised,
            "attacks_injected": self.attacks_injected,
            "note": self.note,
        }


class Alert(Base):
    """A fused-risk alert with its stored explanation payload."""

    __tablename__ = "alert"
    __table_args__ = (
        Index("ix_alert_session", "session_id"),
        Index("ix_alert_severity", "severity"),
        Index("ix_alert_attack_type", "attack_type"),
        Index("ix_alert_data_source", "data_source"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64))
    icao24: Mapped[str] = mapped_column(String(6))
    timestamp: Mapped[str] = mapped_column(String(40))
    risk_score: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    severity: Mapped[str] = mapped_column(String(16))
    attack_type: Mapped[str] = mapped_column(String(32), default="")
    data_source: Mapped[str] = mapped_column(String(32), default=config.DataSource.SIMULATED_CLEAN.value)
    physics_violations_json: Mapped[str] = mapped_column(Text, default="[]")
    shap_drivers_json: Mapped[str] = mapped_column(Text, default="[]")
    created_utc: Mapped[str] = mapped_column(String(40), default=utc_now_iso)

    def as_dict(self, *, with_explanation: bool = True) -> dict:
        import json

        payload = {
            "id": self.id,
            "session_id": self.session_id,
            "icao24": self.icao24,
            "timestamp": self.timestamp,
            "risk_score": self.risk_score,
            "confidence": self.confidence,
            "severity": self.severity,
            "attack_type": self.attack_type,
            "data_source": self.data_source,
            "created_utc": self.created_utc,
        }
        if with_explanation:
            payload["physics_violations"] = json.loads(self.physics_violations_json or "[]")
            payload["shap_drivers"] = json.loads(self.shap_drivers_json or "[]")
        return payload


class TrackPoint(Base):
    """One replayed message with the verdict computed at its update."""

    __tablename__ = "track_point"
    __table_args__ = (
        Index("ix_point_session_track_time", "session_id", "icao24", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64))
    icao24: Mapped[str] = mapped_column(String(6))
    timestamp: Mapped[str] = mapped_column(String(40))
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    altitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    velocity: Mapped[float | None] = mapped_column(Float, nullable=True)
    heading: Mapped[float | None] = mapped_column(Float, nullable=True)
    vertical_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    severity: Mapped[str | None] = mapped_column(String(16), nullable=True)
    attack_type: Mapped[str] = mapped_column(String(32), default="")
    data_source: Mapped[str] = mapped_column(String(32), default=config.DataSource.SIMULATED_CLEAN.value)
    is_alert: Mapped[bool] = mapped_column(Boolean, default=False)
    # the three evidence streams behind the fused risk, for the inspector
    ml_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    physics_risk: Mapped[float | None] = mapped_column(Float, nullable=True)
    physics_rules: Mapped[str] = mapped_column(String(256), default="")
    cross_source: Mapped[float | None] = mapped_column(Float, nullable=True)
    family_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    def as_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "icao24": self.icao24,
            "timestamp": self.timestamp,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude": self.altitude,
            "velocity": self.velocity,
            "heading": self.heading,
            "vertical_rate": self.vertical_rate,
            "risk_score": self.risk_score,
            "confidence": self.confidence,
            "severity": self.severity,
            "attack_type": self.attack_type,
            "data_source": self.data_source,
            "is_alert": self.is_alert,
            "ml_score": self.ml_score,
            "physics_risk": self.physics_risk,
            "physics_rules": [rule for rule in self.physics_rules.split(",") if rule],
            "cross_source": self.cross_source,
            "family_confidence": self.family_confidence,
        }
