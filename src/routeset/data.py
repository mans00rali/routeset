"""Complaint records, JSON-lines IO, calibration/test splits and score matrices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel

from routeset.queues import LABELS


class Complaint(BaseModel):
    id: str
    text: str
    queue: str
    typo: bool = False
    two_issue: bool = False
    disguised: bool = False  # fraud written in card-dispute vocabulary


def write_complaints(path: Path, complaints: list[Complaint]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in complaints:
            fh.write(c.model_dump_json() + "\n")


def read_complaints(path: Path) -> list[Complaint]:
    with path.open(encoding="utf-8") as fh:
        return [Complaint.model_validate_json(line) for line in fh if line.strip()]


def split_indices(n: int, n_cal: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded random calibration/test split; the test set is everything not in calibration."""
    if not 0 < n_cal < n:
        raise ValueError(f"n_cal must be between 1 and {n - 1}, got {n_cal}")
    perm = np.random.default_rng(seed).permutation(n)
    return perm[:n_cal], perm[n_cal:]


def label_indices(complaints: list[Complaint], labels: tuple[str, ...] = LABELS) -> np.ndarray:
    index = {name: i for i, name in enumerate(labels)}
    return np.array([index[c.queue] for c in complaints], dtype=int)


def score_matrix(
    scorer, complaints: list[Complaint], labels: tuple[str, ...] = LABELS
) -> np.ndarray:
    """Probabilities for every complaint, shape (n, K), columns in ``labels`` order."""
    out = np.empty((len(complaints), len(labels)))
    for i, c in enumerate(complaints):
        probs = scorer.score(c.text, list(labels), doc_id=c.id)
        out[i] = [probs[name] for name in labels]
    return out
