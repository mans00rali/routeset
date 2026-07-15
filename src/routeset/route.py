"""Routing decisions from prediction sets."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from routeset.queues import DEADLINES

AUTO = "auto"
TRIAGE = "triage"


@dataclass(frozen=True)
class Decision:
    action: str  # "auto" or "triage"
    queue: str | None  # the queue for an auto-route, else None
    candidates: tuple[str, ...]  # the prediction set; for triage, ordered for the reviewer
    reason: str  # "singleton", "ambiguous" or "empty"
    top_guess: str = field(default="")  # highest-probability label, a hint for triage


def decide(probs: dict[str, float], prediction_set: list[str]) -> Decision:
    """Auto-route a singleton; send larger and empty sets to triage.

    Triage candidates are ordered by probability, highest first, with the earliest response
    deadline breaking ties.
    """
    top = max(probs, key=lambda k: (probs[k], -DEADLINES.get(k, 10**6)))
    if len(prediction_set) == 1:
        return Decision(AUTO, prediction_set[0], tuple(prediction_set), "singleton", top)
    ordered = tuple(sorted(prediction_set, key=lambda k: (-probs[k], DEADLINES.get(k, 10**6), k)))
    reason = "empty" if not prediction_set else "ambiguous"
    return Decision(TRIAGE, None, ordered, reason, top)


def route_batch(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized decision: (auto flags, routed label index or -1) for a (n, K) set mask."""
    auto = mask.sum(axis=1) == 1
    routed = np.where(auto, mask.argmax(axis=1), -1)
    return auto, routed
