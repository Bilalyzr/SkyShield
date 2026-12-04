"""PyTorch sequence detectors: an LSTM autoencoder and a sequence classifier.

Both operate on the ``float32`` sequence tensors of
``ml_pipeline.features.build_windows`` with shape ``(windows, messages,
channels)``, standardized by ``features.FeatureScaler``.

- :class:`LSTMAutoencoder` is the unsupervised detector (PRD 3.2.4): it is
  trained to reconstruct clean windows only, and a window's anomaly score is
  its mean reconstruction error. Novel or adaptive motion reconstructs worse.
- :class:`SequenceClassifier` is the supervised counterpart: an LSTM encoder
  with a linear head over the attack families.

Training is seeded through :func:`ml_pipeline.config.set_global_seeds` and runs
on CPU by default. Checkpoints are ``torch.save`` payloads of tensors and
plain Python values only, so they load with ``weights_only=True``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_pipeline import config
from ml_pipeline.models import BaseDetector, DETECTOR_REGISTRY

AUTOENCODER = "lstm_autoencoder"
AUTOENCODER_TRANSFORMER = "transformer_autoencoder"
CLASSIFIER = "sequence_classifier"
CHECKPOINT_FORMAT = "skyshield-sequence-checkpoint"
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class SequenceConfig:
    """Shape and size of a sequence detector."""

    channels: int
    """Number of feature channels per message."""
    seq_len: int
    """Messages per window."""
    hidden_size: int = 64
    latent_size: int = 16
    num_layers: int = 1
    num_classes: int = 2
    """Only used by the classifier."""
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.channels < 1 or self.seq_len < 1:
            raise ValueError("channels and seq_len must be positive")
        if self.hidden_size < 1 or self.latent_size < 1 or self.num_layers < 1:
            raise ValueError("hidden_size, latent_size and num_layers must be positive")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @classmethod
    def from_sequences(cls, sequences: np.ndarray, **overrides) -> SequenceConfig:
        """Shape inferred from a ``(windows, messages, channels)`` tensor."""
        if sequences.ndim != 3:
            raise ValueError(f"sequences must be 3-dimensional, got shape {sequences.shape}")
        return cls(channels=int(sequences.shape[2]), seq_len=int(sequences.shape[1]), **overrides)


class LSTMAutoencoder(nn.Module):
    """Encode a window to a small latent vector and reconstruct it."""

    def __init__(self, sequence_config: SequenceConfig):
        super().__init__()
        self.cfg = sequence_config
        self.encoder = nn.LSTM(sequence_config.channels, sequence_config.hidden_size, sequence_config.num_layers, batch_first=True)
        self.to_latent = nn.Linear(sequence_config.hidden_size, sequence_config.latent_size)
        self.from_latent = nn.Linear(sequence_config.latent_size, sequence_config.hidden_size)
        self.decoder = nn.LSTM(sequence_config.hidden_size, sequence_config.hidden_size, sequence_config.num_layers, batch_first=True)
        self.output = nn.Linear(sequence_config.hidden_size, sequence_config.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(x)
        latent = self.to_latent(hidden[-1])
        steps = self.from_latent(latent).unsqueeze(1).expand(-1, x.size(1), -1)
        reconstructed, _ = self.decoder(steps)
        return self.output(reconstructed)


class SequenceClassifier(nn.Module):
    """Encode a window and predict its attack family."""

    def __init__(self, sequence_config: SequenceConfig):
        super().__init__()
        self.cfg = sequence_config
        self.encoder = nn.LSTM(sequence_config.channels, sequence_config.hidden_size, sequence_config.num_layers, batch_first=True)
        self.dropout = nn.Dropout(sequence_config.dropout)
        self.head = nn.Linear(sequence_config.hidden_size, sequence_config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(x)
        return self.head(self.dropout(hidden[-1]))


class TransformerAutoencoder(nn.Module):
    """Transformer-encoder autoencoder: same interface as LSTMAutoencoder.

    Encodes (batch, seq_len, channels) via TransformerEncoder layers,
    compresses to latent, then reconstructs the original sequence.
    """

    def __init__(self, sequence_config: SequenceConfig):
        super().__init__()
        self.cfg = sequence_config
        d_model = sequence_config.hidden_size  # must be divisible by nhead
        nhead = 4 if d_model % 4 == 0 else 1

        self.input_proj = nn.Linear(sequence_config.channels, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=sequence_config.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=sequence_config.num_layers)
        self.to_latent = nn.Linear(d_model, sequence_config.latent_size)
        self.from_latent = nn.Linear(sequence_config.latent_size, d_model)
        self.decoder_proj = nn.Linear(d_model, sequence_config.channels)
        self.pos_emb = nn.Parameter(torch.zeros(1, sequence_config.seq_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x) + self.pos_emb[:, : x.size(1), :]  # (B, T, d_model)
        encoded = self.encoder(h)  # (B, T, d_model)
        pooled = encoded.mean(dim=1)  # (B, d_model)
        latent = self.to_latent(pooled)  # (B, latent_size)
        expanded = self.from_latent(latent).unsqueeze(1).expand(-1, x.size(1), -1)
        return self.decoder_proj(expanded)  # (B, T, channels)


@dataclass(frozen=True)
class TrainingHistory:
    """Loss per epoch, ready for ``ui.echart`` timelines."""

    kind: str
    epochs: tuple[dict, ...]

    def as_list(self) -> list[dict]:
        return [dict(epoch) for epoch in self.epochs]


# ---------------------------------------------------------------------------
# Training and inference
# ---------------------------------------------------------------------------


def _loader(sequences: np.ndarray, labels: np.ndarray | None, batch_size: int, shuffle: bool) -> DataLoader:
    tensor = torch.from_numpy(np.array(np.ascontiguousarray(sequences), dtype="float32"))
    dataset = TensorDataset(tensor) if labels is None else TensorDataset(tensor, torch.from_numpy(np.array(labels, dtype="int64")))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype="int64"), minlength=num_classes).astype("float64")
    present = counts > 0
    weights = np.ones(num_classes)
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return torch.tensor(weights, dtype=torch.float32)


def train_autoencoder(
    sequences: np.ndarray,
    *,
    sequence_config: SequenceConfig | None = None,
    architecture: str = AUTOENCODER,
    epochs: int = 10,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    seed: int = config.DEFAULT_SEED,
    validation_sequences: np.ndarray | None = None,
    device: str = "cpu",
) -> tuple[LSTMAutoencoder | TransformerAutoencoder, TrainingHistory]:
    """Fit an LSTM or Transformer autoencoder on clean windows only."""
    config.set_global_seeds(seed)
    sequence_config = sequence_config if sequence_config is not None else SequenceConfig.from_sequences(sequences)
    if architecture == AUTOENCODER:
        model: LSTMAutoencoder | TransformerAutoencoder = LSTMAutoencoder(sequence_config).to(device)
    elif architecture == AUTOENCODER_TRANSFORMER:
        model = TransformerAutoencoder(sequence_config).to(device)
    else:
        raise ValueError(f"unknown autoencoder architecture {architecture!r}; choose from {(AUTOENCODER, AUTOENCODER_TRANSFORMER)}")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    loader = _loader(sequences, None, batch_size, shuffle=True)
    validation_loader = (
        _loader(validation_sequences, None, batch_size, shuffle=False) if validation_sequences is not None else None
    )

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, batches = 0.0, 0
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1
        entry = {"epoch": epoch, "train_loss": total / max(batches, 1)}
        if validation_loader is not None:
            model.eval()
            with torch.no_grad():
                entry["val_loss"] = float(np.mean([float(criterion(model(batch), batch)) for (batch,) in validation_loader]))
        history.append(entry)
    return model, TrainingHistory(architecture, tuple(history))


def autoencoder_errors(
    model: LSTMAutoencoder | TransformerAutoencoder,
    sequences: np.ndarray,
    batch_size: int = 2048,
    device: str = "cpu",
) -> np.ndarray:
    """Per-window mean reconstruction error."""
    model.eval()
    tensor = torch.from_numpy(np.ascontiguousarray(sequences, dtype="float32")).to(device)
    errors = []
    with torch.no_grad():
        for start in range(0, len(tensor), batch_size):
            batch = tensor[start : start + batch_size]
            squared = (model(batch) - batch) ** 2
            errors.append(squared.mean(dim=(1, 2)))
    return torch.cat(errors).cpu().numpy().astype("float64")


def calibrate_threshold(clean_errors: np.ndarray, target_far: float = config.TARGET_FALSE_ALARM_RATE) -> float:
    """Score threshold whose false-alarm rate on clean data is ``target_far``."""
    if not 0.0 < target_far < 1.0:
        raise ValueError("target_far must be in (0, 1)")
    return float(np.quantile(np.asarray(clean_errors, dtype="float64"), 1.0 - target_far))


def train_classifier(
    sequences: np.ndarray,
    labels: np.ndarray,
    *,
    sequence_config: SequenceConfig | None = None,
    epochs: int = 10,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    seed: int = config.DEFAULT_SEED,
    balance_classes: bool = True,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
    device: str = "cpu",
) -> tuple[SequenceClassifier, TrainingHistory]:
    """Fit the sequence classifier on labeled windows."""
    config.set_global_seeds(seed)
    labels = np.asarray(labels, dtype="int64")
    num_classes = int(labels.max()) + 1
    sequence_config = sequence_config if sequence_config is not None else SequenceConfig.from_sequences(sequences, num_classes=num_classes)
    if sequence_config.num_classes < num_classes:
        raise ValueError(f"sequence_config allows {sequence_config.num_classes} classes but labels reach {num_classes}")

    model = SequenceClassifier(sequence_config).to(device)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(labels, sequence_config.num_classes) if balance_classes else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = _loader(sequences, labels, batch_size, shuffle=True)
    validation_loader = _loader(validation[0], validation[1], batch_size, shuffle=False) if validation is not None else None

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, batches = 0.0, 0
        for batch, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), targets)
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1
        entry = {"epoch": epoch, "train_loss": total / max(batches, 1)}
        if validation_loader is not None:
            model.eval()
            with torch.no_grad():
                entry["val_loss"] = float(
                    np.mean([float(criterion(model(batch), targets)) for batch, targets in validation_loader])
                )
        history.append(entry)
    return model, TrainingHistory(CLASSIFIER, tuple(history))


def classifier_probabilities(model: SequenceClassifier, sequences: np.ndarray, batch_size: int = 2048, device: str = "cpu") -> np.ndarray:
    """Class probabilities in the order of the model's output head."""
    model.eval()
    tensor = torch.from_numpy(np.ascontiguousarray(sequences, dtype="float32")).to(device)
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(tensor), batch_size):
            probabilities.append(torch.softmax(model(tensor[start : start + batch_size]), dim=1))
    return torch.cat(probabilities).cpu().numpy().astype("float64")


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def save_checkpoint(path: Path | str, model: nn.Module, meta: dict) -> None:
    """Save a detector. ``meta`` must hold plain Python values only.

    The payload carries the model's :class:`SequenceConfig`, so loading rebuilds
    the architecture without any external configuration.
    """
    if not isinstance(model, (LSTMAutoencoder, TransformerAutoencoder, SequenceClassifier)):
        raise TypeError("save_checkpoint expects a SkyShield sequence detector")
    if isinstance(model, LSTMAutoencoder):
        kind = AUTOENCODER
    elif isinstance(model, TransformerAutoencoder):
        kind = AUTOENCODER_TRANSFORMER
    else:
        kind = CLASSIFIER
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "kind": kind,
        "config": asdict(model.cfg),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "meta": meta,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path | str) -> tuple[nn.Module, dict]:
    """Rebuild a detector and return it with its metadata, in evaluation mode."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise TypeError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    sequence_config = SequenceConfig(**payload["config"])
    kind = payload["kind"]
    if kind == AUTOENCODER:
        model: nn.Module = LSTMAutoencoder(sequence_config)
    elif kind == AUTOENCODER_TRANSFORMER:
        model = TransformerAutoencoder(sequence_config)
    elif kind == CLASSIFIER:
        model = SequenceClassifier(sequence_config)
    else:
        raise TypeError(f"unknown checkpoint kind {kind!r}")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload["meta"]


def clean_for_checkpoint(values) -> dict:
    """Convert numpy scalars in a metadata dict to plain Python values."""
    return {
        key: (value.item() if isinstance(value, np.generic) else value)
        for key, value in values.items()
    }


class SequenceDetector:
    """BaseDetector adapter around LSTMAutoencoder, TransformerAutoencoder, and SequenceClassifier."""

    def __init__(
        self,
        kind: str = AUTOENCODER,
        *,
        sequence_config: SequenceConfig | None = None,
        epochs: int = 10,
        seed: int = config.DEFAULT_SEED,
    ):
        self.kind = kind
        self.sequence_config = sequence_config
        self.epochs = epochs
        self.seed = seed
        self.model: nn.Module | None = None
        self.threshold: float | None = None
        self.meta: dict = {}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("SequenceDetector must be trained or loaded before calling predict_proba")
        if isinstance(self.model, SequenceClassifier):
            probs = classifier_probabilities(self.model, X)
            return np.asarray(1.0 - probs[:, 0], dtype="float64")
        errors = autoencoder_errors(self.model, X)  # type: ignore[arg-type]
        scale = float(self.threshold) if self.threshold and self.threshold > 0 else float(np.max(errors) + 1e-6)
        return np.clip(errors / (2.0 * scale), 0.0, 1.0).astype("float64")

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        if self.kind in (AUTOENCODER, AUTOENCODER_TRANSFORMER):
            clean = X_train[np.asarray(y_train) == 0]
            train_seq = clean if len(clean) > 0 else X_train
            self.model, _ = train_autoencoder(
                train_seq,
                sequence_config=self.sequence_config,
                architecture=self.kind,
                epochs=self.epochs,
                seed=self.seed,
            )
            self.threshold = calibrate_threshold(autoencoder_errors(self.model, train_seq))
            self.meta = clean_for_checkpoint({"kind": self.kind, "threshold": self.threshold, "seed": self.seed})
        elif self.kind == CLASSIFIER:
            self.model, _ = train_classifier(
                X_train,
                y_train,
                sequence_config=self.sequence_config,
                epochs=self.epochs,
                seed=self.seed,
            )
            self.meta = clean_for_checkpoint({"kind": self.kind, "seed": self.seed})
        else:
            raise ValueError(f"unknown sequence detector kind {self.kind!r}")

    def save(self, path: Path | str) -> None:
        if self.model is None:
            raise RuntimeError("SequenceDetector has no trained model to save")
        save_checkpoint(path, self.model, self.meta)

    @classmethod
    def load(cls, path: Path | str) -> "SequenceDetector":
        model, meta = load_checkpoint(path)
        kind = str(meta.get("kind") or (
            AUTOENCODER_TRANSFORMER if isinstance(model, TransformerAutoencoder)
            else AUTOENCODER if isinstance(model, LSTMAutoencoder)
            else CLASSIFIER
        ))
        detector = cls(kind=kind, sequence_config=model.cfg)
        detector.model = model
        detector.threshold = float(meta["threshold"]) if "threshold" in meta and meta["threshold"] is not None else None
        detector.meta = dict(meta)
        return detector


DETECTOR_REGISTRY.update({
    AUTOENCODER: SequenceDetector,
    AUTOENCODER_TRANSFORMER: SequenceDetector,
    CLASSIFIER: SequenceDetector,
})
