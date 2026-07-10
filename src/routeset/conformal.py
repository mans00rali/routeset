"""Split conformal prediction with LAC and APS scores, marginal or Mondrian (per true class)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

METHODS = ("lac", "aps")


def lac_scores(probs: np.ndarray) -> np.ndarray:
    """LAC nonconformity of every label: 1 - p."""
    return 1.0 - probs


def aps_scores(probs: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
    """APS nonconformity of every label: probability mass ranked strictly above it, plus u * p.

    With ``u`` None (non-randomized) the score is the mass above the label, so the top label always
    scores 0. With u drawn Uniform(0, 1) per sample this is the randomized APS score.
    """
    order = np.argsort(-probs, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    above = np.concatenate(
        [np.zeros((probs.shape[0], 1)), np.cumsum(sorted_p, axis=1)[:, :-1]], axis=1
    )
    if u is not None:
        above = above + u[:, None] * sorted_p
    out = np.empty_like(above)
    np.put_along_axis(out, order, above, axis=1)
    return out


def quantile_rank(n: int, alpha: float) -> int:
    """Rank ceil((n + 1)(1 - alpha)), computed with a guard against float round-off."""
    return math.ceil((n + 1) * (1 - alpha) - 1e-9)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile: the rank-th smallest score, or infinity if rank > n."""
    n = len(scores)
    rank = quantile_rank(n, alpha)
    if rank > n:
        return math.inf
    return float(np.sort(scores)[rank - 1])


@dataclass
class ConformalPredictor:
    labels: tuple[str, ...]
    alpha: float = 0.1
    method: str = "lac"
    randomized: bool = False
    mondrian: bool = False
    seed: int = 0
    quantiles: np.ndarray = field(default_factory=lambda: np.empty(0))
    class_counts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if self.randomized and self.method != "aps":
            raise ValueError("randomization only applies to the aps method")

    @classmethod
    def with_quantile(
        cls, labels: tuple[str, ...], method: str, q: float, randomized: bool = False
    ) -> ConformalPredictor:
        """A predictor with a given quantile for every label (used to test set construction)."""
        pred = cls(labels=labels, method=method, randomized=randomized)
        pred.quantiles = np.full(len(labels), q)
        return pred

    def _u(self, n: int, offset: int) -> np.ndarray | None:
        if not self.randomized:
            return None
        return np.random.default_rng(self.seed + offset).random(n)

    def nonconformity(self, probs: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        if self.method == "lac":
            return lac_scores(probs)
        return aps_scores(probs, u)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> ConformalPredictor:
        """Calibrate on held-out probabilities (n, K) and true label indices (n,)."""
        k = len(self.labels)
        scores = self.nonconformity(probs, self._u(len(y), 0))
        true_scores = scores[np.arange(len(y)), y]
        self.class_counts = np.bincount(y, minlength=k)
        if self.mondrian:
            self.quantiles = np.array(
                [conformal_quantile(true_scores[y == c], self.alpha) for c in range(k)]
            )
        else:
            self.quantiles = np.full(k, conformal_quantile(true_scores, self.alpha))
        return self

    def predict_mask(self, probs: np.ndarray) -> np.ndarray:
        """Boolean (n, K) matrix: label k is in the set when its score is at most q_k."""
        if self.quantiles.size == 0:
            raise RuntimeError("predictor is not fitted")
        scores = self.nonconformity(probs, self._u(len(probs), 1))
        return scores <= self.quantiles[None, :]

    def predict_sets(self, probs: np.ndarray) -> list[list[str]]:
        mask = self.predict_mask(probs)
        return [[self.labels[j] for j in np.flatnonzero(row)] for row in mask]

    @property
    def infinite_classes(self) -> list[str]:
        """Labels whose quantile is infinite: too few calibration points, always included."""
        return [name for name, q in zip(self.labels, self.quantiles, strict=True) if math.isinf(q)]

    def required_calibration_points(self) -> int:
        """Smallest calibration size with a finite quantile at this alpha (9 for alpha = 0.1)."""
        n = 1
        while quantile_rank(n, self.alpha) > n:
            n += 1
        return n
