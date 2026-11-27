"""Deterministic kinematic feasibility rules.

The rule engine compares measured motion with limits that no aircraft of a class
can exceed. It uses no learned weight, so its verdicts are identical on every
run and independent of the statistical detectors.

Limits are envelopes of physical possibility, not certification figures. Normal
operations stay far below them: ICAO Doc 8168 Vol. I asks for turns at a bank
angle of 25 degrees or a rate of 3 degrees per second, whichever requires the
lesser bank, which is about 4.6 m/s² of lateral acceleration.

===================================  =====================  =====================  ==========================================
Limit                               transport              light                  Basis
===================================  =====================  =====================  ==========================================
Ground speed                        400 m/s                200 m/s                Maximum operating Mach number (14 CFR 25.1505): the fastest civil jets reach about 0.94, which is 277 m/s at the ISA
                                                                                  tropopause (216.65 K), plus a jet-stream tailwind of more than 275 mph, 123 m/s (NOAA, "The Jet Stream").
                                                                                  Light aeroplanes: never-exceed speeds near 200 kt plus a strong tailwind.
Horizontal acceleration             22.47 m/s²             35.96 m/s²             Centripetal acceleration g·sqrt(n² − 1) of a level turn at the positive limit
                                                                                  manoeuvring load factor n: 2.5 for transport-category aeroplanes (14 CFR
                                                                                  25.337(b)); 3.8 for normal-category aeroplanes (14 CFR 23.337 before
                                                                                  Amendment 23-64).
Climb rate                          40 m/s                 20 m/s                 Engineering envelope. Steady climb rate is excess thrust times speed
                                                                                  divided by weight; no civil aeroplane has the thrust-to-weight ratio to
                                                                                  exceed these rates.
Descent rate                        50 m/s                 30 m/s                 Engineering envelope. About 10,000 ft/min in a transport aeroplane's
                                                                                  steepest emergency descent.
Turn rate                           25.7 °/s               68.7 °/s               The acceleration limit divided by a reference speed at which the class can
                                                                                  still manoeuvre: 50 m/s for transport, 30 m/s for light aeroplanes.
===================================  =====================  =====================  ==========================================

The vertical limits are engineering judgement, not quoted figures. Calibrate
all limits against real data before drawing conclusions from them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from ml_pipeline import features

STANDARD_GRAVITY = 9.80665

#: Positive limit manoeuvring load factors (14 CFR 25.337(b); 14 CFR 23.337 before Amendment 23-64).
TRANSPORT_LOAD_FACTOR = 2.5
LIGHT_LOAD_FACTOR = 3.8

#: Score steepness. The logistic is centred on the limit: 0.12 at 90% of it,
#: 0.5 at the limit and 0.98 at 120% of it.
SCORE_SLOPE = 20.0


def horizontal_acceleration(load_factor: float) -> float:
    """Centripetal acceleration in m/s² of a level turn at a positive load factor."""
    return STANDARD_GRAVITY * math.sqrt(load_factor**2 - 1.0)


def turn_rate(acceleration: float, speed: float) -> float:
    """Turn rate in degrees per second at which ``speed`` produces ``acceleration``."""
    return math.degrees(acceleration / speed)


@dataclass(frozen=True)
class KinematicLimits:
    """Motion that no aircraft of a class can exceed."""

    max_ground_speed_mps: float
    max_horizontal_acceleration_mps2: float
    max_climb_rate_mps: float
    max_descent_rate_mps: float
    max_turn_rate_dps: float


AIRCRAFT_CLASS_LIMITS: dict[str, KinematicLimits] = {
    "transport": KinematicLimits(
        max_ground_speed_mps=400.0,
        max_horizontal_acceleration_mps2=horizontal_acceleration(TRANSPORT_LOAD_FACTOR),
        max_climb_rate_mps=40.0,
        max_descent_rate_mps=50.0,
        max_turn_rate_dps=turn_rate(horizontal_acceleration(TRANSPORT_LOAD_FACTOR), 50.0),
    ),
    "light": KinematicLimits(
        max_ground_speed_mps=200.0,
        max_horizontal_acceleration_mps2=horizontal_acceleration(LIGHT_LOAD_FACTOR),
        max_climb_rate_mps=20.0,
        max_descent_rate_mps=30.0,
        max_turn_rate_dps=turn_rate(horizontal_acceleration(LIGHT_LOAD_FACTOR), 30.0),
    ),
}

DEFAULT_AIRCRAFT_CLASS = "transport"


def get_limits(aircraft_class: str = DEFAULT_AIRCRAFT_CLASS) -> KinematicLimits:
    try:
        return AIRCRAFT_CLASS_LIMITS[aircraft_class]
    except KeyError:
        raise ValueError(
            f"unknown aircraft class {aircraft_class!r}; known classes: {sorted(AIRCRAFT_CLASS_LIMITS)}"
        ) from None


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


class Rule(str, Enum):
    POSITION_JUMP = "position_jump"
    """Two consecutive messages are further apart than the aircraft could travel in the time between them."""
    HORIZONTAL_ACCELERATION = "horizontal_acceleration"
    """The change of the ground velocity vector exceeds the class's structural limit."""
    CLIMB_RATE = "climb_rate"
    """The aircraft climbs faster than the class can."""
    DESCENT_RATE = "descent_rate"
    """The aircraft descends faster than the class can."""
    TURN_RATE = "turn_rate"
    """The track angle changes faster than the class can turn."""


@dataclass(frozen=True)
class RuleInput:
    """Where a rule reads its observation. ``sign`` of −1 turns a descent into a magnitude."""

    rule: Rule
    column: str
    limit: str
    sign: float = 1.0


#: Observations per message transition (columns of ``features.add_kinematics``).
TRANSITION_INPUTS: tuple[RuleInput, ...] = (
    RuleInput(Rule.POSITION_JUMP, "implied_speed_mps", "max_ground_speed_mps"),
    RuleInput(Rule.HORIZONTAL_ACCELERATION, "horizontal_accel_mps2", "max_horizontal_acceleration_mps2"),
    RuleInput(Rule.CLIMB_RATE, "vertical_rate_mps", "max_climb_rate_mps"),
    RuleInput(Rule.DESCENT_RATE, "vertical_rate_mps", "max_descent_rate_mps", sign=-1.0),
    RuleInput(Rule.TURN_RATE, "abs_turn_rate_dps", "max_turn_rate_dps"),
)

#: Observations per window (the extremes of a ``features.build_windows`` table).
WINDOW_INPUTS: tuple[RuleInput, ...] = (
    RuleInput(Rule.POSITION_JUMP, "implied_speed_mps_max", "max_ground_speed_mps"),
    RuleInput(Rule.HORIZONTAL_ACCELERATION, "horizontal_accel_mps2_max", "max_horizontal_acceleration_mps2"),
    RuleInput(Rule.CLIMB_RATE, "vertical_rate_mps_max", "max_climb_rate_mps"),
    RuleInput(Rule.DESCENT_RATE, "vertical_rate_mps_min", "max_descent_rate_mps", sign=-1.0),
    RuleInput(Rule.TURN_RATE, "abs_turn_rate_dps_max", "max_turn_rate_dps"),
)


@dataclass(frozen=True)
class Violation:
    """One transition that broke a rule."""

    rule: Rule
    icao24: str
    timestamp: pd.Timestamp
    observed: float
    limit: float
    excess: float
    """Observed value divided by the limit. A violation has ``excess >= 1``."""


@dataclass(frozen=True)
class TrackAssessment:
    """Verdict of the rule engine for one track."""

    aircraft_class: str
    limits: KinematicLimits
    risk_score: float
    """Continuous score in [0, 1]: 0 when every rule is far from its limit."""
    violations: tuple[Violation, ...]
    max_excess: dict[str, float]
    """Largest excess per rule; NaN when the rule could not be evaluated."""

    @property
    def rules_triggered(self) -> tuple[str, ...]:
        return tuple(rule for rule in Rule if self.max_excess.get(rule.value, float("nan")) >= 1.0)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def rule_score(excess):
    """Continuous score in [0, 1] of one rule from its excess: 0.5 at the limit."""
    return 1.0 / (1.0 + np.exp(-SCORE_SLOPE * (np.asarray(excess, dtype="float64") - 1.0)))


def combine_rule_scores(scores) -> np.ndarray:
    """Noisy-OR of rule scores along the last axis. An unevaluated rule carries no evidence."""
    return 1.0 - (1.0 - np.nan_to_num(np.asarray(scores, dtype="float64"), nan=0.0)).prod(axis=-1)


def excess_table(frame: pd.DataFrame, limits: KinematicLimits, inputs: tuple[RuleInput, ...]) -> pd.DataFrame:
    """Observed value divided by its limit for every rule; NaN where the rule was not evaluated."""
    missing = [item.column for item in inputs if item.column not in frame.columns]
    if missing:
        raise ValueError(f"frame lacks the columns {missing}; build it with ml_pipeline.features first")
    return pd.DataFrame(
        {item.rule.value: item.sign * frame[item.column].to_numpy(dtype="float64") / getattr(limits, item.limit)
         for item in inputs},
        index=frame.index,
    )


def assess_windows(
    windows: pd.DataFrame,
    limits: KinematicLimits | None = None,
    aircraft_class: str = DEFAULT_AIRCRAFT_CLASS,
) -> pd.DataFrame:
    """Physics verdict for every window of a ``features.build_windows`` table.

    Returns a frame with the same index holding ``physics_risk``, a boolean
    ``physics_violation``, the ``physics_rules`` triggered, and each rule's excess.
    """
    limits = limits if limits is not None else get_limits(aircraft_class)
    excess = excess_table(windows, limits, WINDOW_INPUTS)
    triggered = excess >= 1.0
    present = [np.where(triggered[rule.value].to_numpy(), rule.value, "") for rule in Rule]
    return pd.DataFrame(
        {
            "physics_risk": combine_rule_scores(rule_score(excess.to_numpy())),
            "physics_violation": triggered.any(axis=1).to_numpy(),
            "physics_rules": [",".join(name for name in names if name) for names in zip(*present)],
            **{f"{rule.value}_excess": excess[rule.value] for rule in Rule},
        },
        index=windows.index,
    )


def assess_track(
    track: pd.DataFrame,
    limits: KinematicLimits | None = None,
    aircraft_class: str = DEFAULT_AIRCRAFT_CLASS,
    window: features.WindowConfig | None = None,
) -> TrackAssessment:
    """Physics verdict for every transition of a track, with each violation listed."""
    limits = limits if limits is not None else get_limits(aircraft_class)
    kinematics = features.add_kinematics(track, window or features.WindowConfig())
    excess = excess_table(kinematics, limits, TRANSITION_INPUTS)

    violations = []
    for item in TRANSITION_INPUTS:
        values = excess[item.rule.value].to_numpy()
        for position in np.flatnonzero(values >= 1.0):
            violations.append(
                Violation(
                    rule=item.rule,
                    icao24=kinematics["icao24"].iat[position],
                    timestamp=kinematics["timestamp"].iat[position],
                    observed=float(kinematics[item.column].iat[position]),
                    limit=float(getattr(limits, item.limit)),
                    excess=float(values[position]),
                )
            )

    strongest = {rule.value: float(rule_scores.max()) if rule_scores.notna().any() else float("nan")
                 for rule, rule_scores in ((item.rule, excess[item.rule.value]) for item in TRANSITION_INPUTS)}
    scores = np.array([value for value in strongest.values() if not math.isnan(value)])
    return TrackAssessment(
        aircraft_class=aircraft_class,
        limits=limits,
        risk_score=float(combine_rule_scores(rule_score(scores))) if scores.size else 0.0,
        violations=tuple(violations),
        max_excess=strongest,
    )
