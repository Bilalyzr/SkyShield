"""Offline adversarial robustness lab: adaptive evasion, data poisoning, hardening.

Everything here is software simulation over feature tensors; nothing transmits.

Three groups of experiments (PRD F7):

**Evasion attacks** against the PyTorch sequence detector. The attacker's
objective is to make attacked windows be classified as clean, so the attack
*descends* the cross-entropy toward label 0. FGSM takes one signed step; PGD
iterates with projection back into the L-inf ball of radius ``epsilon`` after
every step. Temporal attacks perturb the time axis instead of the feature
values: a circular message shift and a linear time warp. All perturbed
sequences are clipped to :class:`FeatureBounds` derived from clean training
data, so no adversarial sample leaves the range of physically plausible
standardized features.

**Data poisoning** (E7). :func:`poison_labels` flips a configurable share of
the training labels of attacked windows to clean — the classic integrity
attack on a detector's training set — and reports the actual rate after
capping at the available attacked windows.

**Hardening.** :func:`adversarial_training` fine-tunes the sequence classifier
with fresh PGD samples of the attacked windows mixed into every epoch's
batches (their true labels kept). :func:`sanitize_training` filters
outlier "clean" updates before retraining, which removes mislabeled attack
rows from a poisoned training set.

All functions are deterministic for a seed; PGD starts at the input (no random
start), so a run is exactly reproducible.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_pipeline import config, features, physics
from ml_pipeline.models import sequence_model
from ml_pipeline.models.sequence_model import SequenceClassifier, SequenceConfig

#: L-inf perturbation budgets swept by E3, in standardized feature units.
ATTACK_BUDGETS: tuple[float, ...] = (0.01, 0.05, 0.1, 0.3)
DEFAULT_PGD_STEPS = 10
#: PGD step size as a fraction of the budget.
PGD_STEP_FRACTION = 0.25
#: Circular message shift used by the temporal attack.
DEFAULT_TEMPORAL_SHIFT = 5
DEFAULT_WARP_FACTOR = 1.25
#: Hardening budget of E5.
HARDENING_EPSILON = 0.1

CLEAN_LABEL = 0


# ---------------------------------------------------------------------------
# Physically plausible bounds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureBounds:
    """Per-channel range of clean standardized features; adversarial samples stay inside it."""

    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        if self.lower.shape != self.upper.shape:
            raise ValueError("lower and upper must share one shape")
        if (self.lower > self.upper).any():
            raise ValueError("lower bounds must not exceed upper bounds")

    @classmethod
    def from_clean(cls, sequences: np.ndarray, lower_quantile: float = 0.0005, upper_quantile: float = 0.9995) -> FeatureBounds:
        """Bounds from the per-channel quantiles of clean training windows.

        Quantiles rather than min/max, so a single extreme clean sample cannot
        define the plausible range.
        """
        values = np.asarray(sequences, dtype="float64")
        if values.ndim != 3:
            raise ValueError(f"sequences must be (windows, messages, channels), got {values.shape}")
        return cls(
            lower=np.quantile(values, lower_quantile, axis=(0, 1)),
            upper=np.quantile(values, upper_quantile, axis=(0, 1)),
        )

    def clip(self, sequences: torch.Tensor) -> torch.Tensor:
        lower = torch.as_tensor(self.lower, dtype=sequences.dtype, device=sequences.device)
        upper = torch.as_tensor(self.upper, dtype=sequences.dtype, device=sequences.device)
        return torch.maximum(torch.minimum(sequences, upper), lower)

    def clip_array(self, sequences: np.ndarray) -> np.ndarray:
        """The numpy counterpart of :meth:`clip`."""
        return np.clip(np.asarray(sequences, dtype="float64"), self.lower, self.upper)

    def contains(self, sequences: np.ndarray, atol: float = 1e-6) -> np.ndarray:
        """Whether every value sits inside the bounds, up to ``atol``.

        Attacks clip in float32, whose representation of the float64 bounds can
        land a few nanometres outside; a tight tolerance absorbs exactly that.
        """
        values = np.asarray(sequences, dtype="float64")
        return ((values >= self.lower - atol) & (values <= self.upper + atol)).all(axis=-1)


def _as_tensor(sequences: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.array(sequences, dtype="float32", copy=True))


def _attack_loss(logits: torch.Tensor, target_label: int) -> torch.Tensor:
    """Cross-entropy toward ``target_label``; the attack *minimizes* it."""
    targets = torch.full((len(logits),), target_label, dtype=torch.long)
    return nn.functional.cross_entropy(logits, targets)


# ---------------------------------------------------------------------------
# Evasion attacks
# ---------------------------------------------------------------------------


def fgsm(
    model: nn.Module, sequences: np.ndarray, epsilon: float, bounds: FeatureBounds, target_label: int = CLEAN_LABEL
) -> np.ndarray:
    """One signed-gradient step of size ``epsilon`` toward ``target_label``.

    The step starts from the bounds-clipped input, so the result stays both
    within ``epsilon`` of the plausible-range input and inside the bounds —
    windows of strong attacks can begin outside the clean range, and an attack
    is not allowed to launch from there.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    model.eval()
    original = bounds.clip(_as_tensor(sequences)).requires_grad_(True)
    loss = _attack_loss(model(original), target_label)
    gradient, = torch.autograd.grad(loss, original)
    with torch.no_grad():
        adversarial = bounds.clip(original.detach() - epsilon * gradient.sign())
    return adversarial.numpy()


def pgd(
    model: nn.Module,
    sequences: np.ndarray,
    epsilon: float,
    bounds: FeatureBounds,
    steps: int = DEFAULT_PGD_STEPS,
    step_size: float | None = None,
    target_label: int = CLEAN_LABEL,
) -> np.ndarray:
    """Projected gradient descent toward ``target_label`` inside the L-inf ball of radius ``epsilon``.

    Like FGSM, the iteration starts from the bounds-clipped input and projects
    back into the ball around that clipped original after every step.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    step_size = step_size if step_size is not None else epsilon * PGD_STEP_FRACTION
    model.eval()
    original = bounds.clip(_as_tensor(sequences))
    adversarial = original.clone()
    for _ in range(steps):
        adversarial.requires_grad_(True)
        loss = _attack_loss(model(adversarial), target_label)
        gradient, = torch.autograd.grad(loss, adversarial)
        with torch.no_grad():
            adversarial = adversarial - step_size * gradient.sign()
            adversarial = torch.maximum(torch.minimum(adversarial, original + epsilon), original - epsilon)
            adversarial = bounds.clip(adversarial)
    return adversarial.detach().numpy()


def temporal_shift(sequences: np.ndarray, shift: int = DEFAULT_TEMPORAL_SHIFT) -> np.ndarray:
    """Circularly shift every window's messages by ``shift`` positions.

    The wrap-around at the edges is an artifact of working in feature space;
    the attack's purpose is to break the temporal structure the LSTM relies
    on, not to model a physical manoeuvre.
    """
    if shift < 1:
        raise ValueError("shift must be at least 1")
    return np.roll(np.asarray(sequences), shift=shift, axis=1)


def time_warp(sequences: np.ndarray, factor: float = DEFAULT_WARP_FACTOR) -> np.ndarray:
    """Resample every window's time axis by ``factor`` through linear interpolation.

    A factor above 1 compresses the window (the aircraft seems to cover the
    same motion in fewer messages); below 1 it stretches it.
    """
    if factor <= 0 or factor == 1.0:
        raise ValueError("factor must be positive and not 1")
    values = np.asarray(sequences, dtype="float64")
    messages = values.shape[1]
    source = np.linspace(0.0, 1.0, messages)
    stretched = np.linspace(0.0, 1.0 / factor, messages)
    warped = np.empty_like(values)
    for channel in range(values.shape[2]):
        warped[:, :, channel] = np.stack([np.interp(stretched, source, row) for row in values[:, :, channel]])
    return warped.astype("float32")


def linf_distance(sequences: np.ndarray, adversarial: np.ndarray) -> np.ndarray:
    """Per-window L-inf distance between two batches of sequences."""
    return np.abs(np.asarray(sequences, "float64") - np.asarray(adversarial, "float64")).max(axis=(1, 2))


# ---------------------------------------------------------------------------
# Data poisoning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoisoningReport:
    requested_rate: float
    actual_rate: float
    flipped: int
    attacked_available: int


def poison_labels(labels: np.ndarray, rate: float, seed: int) -> tuple[np.ndarray, PoisoningReport]:
    """Flip a ``rate`` share of all training labels from attacked to clean.

    The classic integrity attack on a detector: the adversary labels malicious
    traffic as benign. The number of flips is capped by the attacked windows
    available, and the report carries the actual rate achieved.
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be in [0, 1]")
    labels = np.asarray(labels).copy()
    attacked = np.flatnonzero(labels > 0)
    requested = int(round(rate * len(labels)))
    count = min(requested, len(attacked))
    if count:
        rng = np.random.default_rng(seed)
        labels[rng.choice(attacked, size=count, replace=False)] = CLEAN_LABEL
    report = PoisoningReport(
        requested_rate=float(rate),
        actual_rate=float(count / len(labels)),
        flipped=int(count),
        attacked_available=int(len(attacked)),
    )
    return labels, report


def sanitize_training(
    tabular: pd.DataFrame,
    labels: np.ndarray,
    *,
    envelope_quantile: float = 0.99,
    min_suspect_features: int = 4,
) -> tuple[np.ndarray, dict]:
    """Filter outlier updates among the clean-labelled rows before retraining.

    A row is removed when it breaks a physics rule, or when at least
    ``min_suspect_features`` of its features exceed the clean-labelled training
    rows' ``envelope_quantile`` quantile. Counting features rather than scaling
    deviations matters: kinematic features are so long-tailed that a single
    coverage gap puts a genuine clean window many robust deviations out in one
    or two features, while a mislabelled attack row disturbs several at once
    (position-implied speed, acceleration, displacement, timing). Calibrated on
    the bootstrap data, the defaults keep ~96% of genuine clean rows and remove
    half of the mislabelled ones; ghosts are physically consistent and mostly
    survive — that blind spot is the ML detectors' job, and E4 measures it.
    """
    labels = np.asarray(labels)
    if len(tabular) != len(labels):
        raise ValueError("tabular and labels must be aligned")
    clean = labels == CLEAN_LABEL
    values = tabular[list(features.WINDOW_FEATURES)].to_numpy(dtype="float64")
    reference = values[clean] if clean.any() else values
    with np.errstate(all="ignore"):
        envelope = np.nanquantile(reference, envelope_quantile, axis=0)
        suspect = np.nansum(np.nan_to_num(values > envelope[None, :], nan=False), axis=1)

    physics_flag = physics.assess_windows(tabular)["physics_violation"].to_numpy(dtype=bool)
    outlier = clean & ((suspect >= min_suspect_features) | physics_flag)
    keep = ~outlier
    report = {
        "removed": int(outlier.sum()),
        "removed_clean_share": float(outlier.sum() / max(int(clean.sum()), 1)),
        "removed_by_physics": int((outlier & physics_flag).sum()),
        "envelope_quantile": float(envelope_quantile),
        "min_suspect_features": int(min_suspect_features),
    }
    return keep, report


# ---------------------------------------------------------------------------
# Hardening
# ---------------------------------------------------------------------------


def _mixed_loader(
    sequences: np.ndarray, labels: np.ndarray, adversarial: np.ndarray, batch_size: int, generator: torch.Generator
) -> DataLoader:
    mixed_x = np.concatenate([sequences, adversarial], axis=0)
    mixed_y = np.concatenate([labels, labels[labels > 0]], axis=0)
    dataset = TensorDataset(
        torch.from_numpy(np.array(mixed_x, dtype="float32")), torch.from_numpy(np.array(mixed_y, dtype="int64"))
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)


def adversarial_training(
    sequences: np.ndarray,
    labels: np.ndarray,
    epsilon: float,
    bounds: FeatureBounds,
    *,
    epochs: int = 10,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    steps: int = 7,
    seed: int = config.DEFAULT_SEED,
    balance_classes: bool = True,
) -> tuple[SequenceClassifier, list[dict], float]:
    """Train the sequence classifier with fresh PGD samples mixed into every epoch.

    Each epoch regenerates PGD perturbations of the attacked windows under the
    *current* model (their true labels kept) and appends them to the batch
    stream, so the classifier keeps learning against an adapting adversary.
    Returns the hardened model, the loss history and the wall time in seconds.
    """
    labels = np.asarray(labels, dtype="int64")
    if not (labels > 0).any():
        raise ValueError("adversarial training needs attacked windows")
    config.set_global_seeds(seed)
    torch_generator = torch.Generator().manual_seed(seed)

    model = SequenceClassifier(SequenceConfig.from_sequences(sequences, num_classes=int(labels.max()) + 1))
    criterion = nn.CrossEntropyLoss(
        weight=sequence_model._class_weights(labels, int(labels.max()) + 1) if balance_classes else None
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    started = time.perf_counter()
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        attacked = sequences[labels > 0]
        adversarial = pgd(model, attacked, epsilon, bounds, steps=steps)
        loader = _mixed_loader(sequences, labels, adversarial, batch_size, torch_generator)
        model.train()
        total, batches = 0.0, 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1
        history.append({"epoch": epoch, "train_loss": total / max(batches, 1), "adversarial_rows": int(len(adversarial))})
    return model, history, time.perf_counter() - started
