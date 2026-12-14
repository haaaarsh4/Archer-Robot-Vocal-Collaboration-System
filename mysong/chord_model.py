from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from mysong.corpus import Song
from mysong.melody import Melody
from mysong.theory import core_index

FEATURE_NAMES: tuple[str, ...] = (
    *(f"chroma_{i}" for i in range(12)),
    *(f"strong_{i}" for i in range(12)),
    *(f"onset_{i}" for i in range(12)),
    *(f"tail_{i}" for i in range(12)),
    "log_duration",
    "phase_sin",
    "phase_cos",
    "mode",
)
N_FEATURES = len(FEATURE_NAMES)


def _logsumexp(values: np.ndarray, axis: int, keepdims: bool = False) -> np.ndarray:
    top = np.max(values, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    out = np.log(np.sum(np.exp(values - top), axis=axis, keepdims=True) + 1e-300) + top
    return out if keepdims else np.squeeze(out, axis=axis)

def _normalise(vector: np.ndarray) -> np.ndarray:
    total = float(vector.sum())
    if total <= 0:
        return np.zeros(12, dtype=np.float64)
    return vector / total

def extract_features(
    melody: Melody,
    start: float,
    end: float,
    *,
    mode: str | int = "major",
    rotation: int = 0,
) -> np.ndarray:
    index = [(pc + int(rotation)) % 12 for pc in range(12)]
    frame = melody.frame_beats
    total_frames = len(melody.chroma)
    i = min(total_frames, max(0, int(round(float(start) / frame))))
    j = min(total_frames, max(0, int(round(float(end) / frame))))
    if j <= i:
        j = min(total_frames, i + 1)
    prefix = melody.prefix
    strong = melody.strong_prefix
    step = max(1, int(round(1.0 / frame)))

    chroma = _normalise((prefix[j] - prefix[i])[index])
    strong_chroma = _normalise((strong[j] - strong[i])[index])
    onset = _normalise((prefix[min(j, i + step)] - prefix[i])[index])
    tail = _normalise((prefix[j] - prefix[max(i, j - step)])[index])

    meter = max(melody.beats_per_bar, 1.0)
    duration = np.log2(max(1.0, float(end) - float(start))) / 5.0
    phase = ((float(start) % meter) / meter) * 2.0 * np.pi
    mode_value = 1.0 if (isinstance(mode, int) and mode == 1) or str(mode).startswith("min") else 0.0

    return np.concatenate([
        chroma,
        strong_chroma,
        onset,
        tail,
        np.asarray([duration, np.sin(phase), np.cos(phase), mode_value]),
    ]).astype(np.float64)

@dataclass
class ChordClassifier:
    weights: np.ndarray
    bias: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    classes: np.ndarray
    log_prior: np.ndarray | None = None
    n_states: int = 60

    def __post_init__(self) -> None:
        self.weights = np.asarray(self.weights, dtype=np.float64)
        self.bias = np.asarray(self.bias, dtype=np.float64)
        self.mean = np.asarray(self.mean, dtype=np.float64)
        self.scale = np.asarray(self.scale, dtype=np.float64)
        self.classes = np.asarray(self.classes, dtype=np.int64)
        if self.log_prior is not None:
            self.log_prior = np.asarray(self.log_prior, dtype=np.float64)

    def predict_log_proba(
        self, features: np.ndarray, *, prior_correction: float = 0.0
    ) -> np.ndarray:
        single = features.ndim == 1
        matrix = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if matrix.shape[1] != len(self.mean):
            raise ValueError(f"expected {len(self.mean)} features, got {matrix.shape[1]}")
        standardised = (matrix - self.mean) / np.maximum(self.scale, 1e-9)
        logits = standardised @ self.weights.T + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True) + 1e-12)
        out = np.full((matrix.shape[0], self.n_states), -20.0, dtype=np.float64)
        out[:, self.classes] = log_probs
        if prior_correction and self.log_prior is not None:
            adjusted = out - float(prior_correction) * self.log_prior[None, :]
            adjusted -= _logsumexp(adjusted, axis=1, keepdims=True)
            out = adjusted
        return out[0] if single else out

    def log_proba(self, features: np.ndarray, *, prior_correction: float = 0.0) -> np.ndarray:
        return self.predict_log_proba(features, prior_correction=prior_correction)

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "clf_weights": self.weights,
            "clf_bias": self.bias,
            "clf_mean": self.mean,
            "clf_scale": self.scale,
            "clf_classes": self.classes,
            "clf_log_prior": self.log_prior if self.log_prior is not None else np.zeros(60),
        }

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> "ChordClassifier":
        return cls(
            weights=arrays["clf_weights"],
            bias=arrays["clf_bias"],
            mean=arrays["clf_mean"],
            scale=arrays["clf_scale"],
            classes=arrays["clf_classes"],
            log_prior=arrays.get("clf_log_prior"),
        )

def build_dataset(
    songs: Sequence[Song],
    *,
    min_duration: float = 1.0,
    window_lengths: Sequence[int] = (1, 2, 4),
    window_step: int = 1,
    include_spans: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    labels: list[int] = []
    for song in songs:
        relative = song.in_tonic_relative()
        melody = Melody.from_notes(relative.notes, beats_per_bar=relative.beats_per_bar)
        if include_spans:
            for span in relative.chords:
                if span.duration < min_duration:
                    continue
                rows.append(extract_features(
                    melody,
                    span.onset,
                    span.onset + span.duration,
                    mode=relative.key.mode,
                ))
                labels.append(core_index(span.chord))

        total = int(np.floor(melody.total_beats))
        for start in range(0, total, max(1, int(window_step))):
            for length in window_lengths:
                end = start + length
                if end > total:
                    continue
                best = None
                overlap = 0.0
                for span in relative.chords:
                    shared = min(end, span.end) - max(start, span.onset)
                    if shared > overlap:
                        best, overlap = span.chord, shared
                if best is None or overlap < 0.6 * length:
                    continue
                rows.append(extract_features(
                    melody, start, end, mode=relative.key.mode
                ))
                labels.append(core_index(best))
    if not rows:
        raise ValueError("no usable chord spans")
    return np.vstack(rows), np.asarray(labels, dtype=np.int64)

def train_classifier(
    songs: Sequence[Song],
    *,
    C: float = 0.2,
    max_iter: int = 300,
    seed: int = 0,
) -> tuple[ChordClassifier, dict]:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "training the chord classifier needs scikit-learn "
            "(pip install scikit-learn); inference does not"
        ) from exc

    features, labels = build_dataset(songs)
    scaler = StandardScaler().fit(features)
    scaled = scaler.transform(features)
    model = LogisticRegression(
        C=float(C),
        max_iter=int(max_iter),
        random_state=int(seed),
        solver="lbfgs",
    )
    model.fit(scaled, labels)
    counts = np.bincount(labels, minlength=60).astype(np.float64)
    log_prior = np.log((counts + 1.0) / (counts.sum() + 60.0))
    classifier = ChordClassifier(
        weights=model.coef_,
        bias=model.intercept_,
        mean=scaler.mean_,
        scale=scaler.scale_,
        classes=model.classes_,
        log_prior=log_prior,
    )
    probabilities = classifier.predict_log_proba(features)
    top = np.argsort(probabilities, axis=1)[:, ::-1][:, :3]
    top1 = float(np.mean(top[:, 0] == labels))
    top3 = float(np.mean(np.any(top == labels[:, None], axis=1)))
    report = {
        "samples": int(len(labels)),
        "features": int(features.shape[1]),
        "classes": int(len(model.classes_)),
        "train_top1": round(top1, 4),
        "train_top3": round(top3, 4),
        "C": float(C),
    }
    return classifier, report
