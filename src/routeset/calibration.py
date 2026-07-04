"""Persisted calibration: the quantiles `route` needs, as JSON."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from routeset.conformal import ConformalPredictor


class Calibration(BaseModel):
    method: str
    randomized: bool
    mondrian: bool
    alpha: float
    n_cal: int
    seed: int
    labels: list[str]
    class_counts: dict[str, int]
    quantiles: dict[str, float | None]  # None stands for infinity
    infinite_classes: list[str]

    @classmethod
    def from_predictor(cls, pred: ConformalPredictor, n_cal: int) -> Calibration:
        return cls(
            method=pred.method,
            randomized=pred.randomized,
            mondrian=pred.mondrian,
            alpha=pred.alpha,
            n_cal=n_cal,
            seed=pred.seed,
            labels=list(pred.labels),
            class_counts={
                name: int(c) for name, c in zip(pred.labels, pred.class_counts, strict=True)
            },
            quantiles={
                name: None if math.isinf(q) else float(q)
                for name, q in zip(pred.labels, pred.quantiles, strict=True)
            },
            infinite_classes=pred.infinite_classes,
        )

    def predictor(self) -> ConformalPredictor:
        pred = ConformalPredictor(
            labels=tuple(self.labels),
            alpha=self.alpha,
            method=self.method,
            randomized=self.randomized,
            mondrian=self.mondrian,
            seed=self.seed,
        )
        pred.quantiles = np.array(
            [
                math.inf if self.quantiles[name] is None else self.quantiles[name]
                for name in self.labels
            ]
        )
        pred.class_counts = np.array([self.class_counts[name] for name in self.labels])
        return pred

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Calibration:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
