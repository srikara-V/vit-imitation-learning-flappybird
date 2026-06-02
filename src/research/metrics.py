"""Classification and rollout metrics with confidence intervals."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    flap_rate_true: float
    flap_rate_pred: float
    n_samples: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class RolloutMetrics:
    mean_score: float
    std_score: float
    median_score: float
    min_score: int
    max_score: int
    ci95_low: float
    ci95_high: float
    n_episodes: int
    scores: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["scores"] = list(self.scores)
        return d


def compute_classification_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> ClassificationMetrics:
    preds = logits.argmax(dim=-1)
    tp = ((preds == 1) & (targets == 1)).sum().item()
    fp = ((preds == 1) & (targets == 0)).sum().item()
    fn = ((preds == 0) & (targets == 1)).sum().item()
    tn = ((preds == 0) & (targets == 0)).sum().item()
    n = int(targets.numel())
    accuracy = (tp + tn) / max(1, n)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    flap_true = (targets == 1).float().mean().item()
    flap_pred = (preds == 1).float().mean().item()
    return ClassificationMetrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        flap_rate_true=flap_true,
        flap_rate_pred=flap_pred,
        n_samples=n,
    )


def summarize_scores(scores: list[int] | np.ndarray) -> RolloutMetrics:
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return RolloutMetrics(0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0, tuple())
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = std / np.sqrt(n) if n > 1 else 0.0
    ci_half = 1.96 * se
    return RolloutMetrics(
        mean_score=mean,
        std_score=std,
        median_score=float(np.median(arr)),
        min_score=int(arr.min()),
        max_score=int(arr.max()),
        ci95_low=mean - ci_half,
        ci95_high=mean + ci_half,
        n_episodes=n,
        scores=tuple(int(s) for s in arr),
    )


def class_weights_from_actions(actions: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights for binary {0, 1} actions."""
    counts = np.bincount(actions.astype(np.int64), minlength=2).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)
