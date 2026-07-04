"""Top-1 routing with a max-probability threshold, matched to a target auto-route rate."""

from __future__ import annotations

import numpy as np


def threshold_for_rate(probs: np.ndarray, target_rate: float) -> float:
    """Smallest max-probability threshold whose auto-route rate is closest to ``target_rate``.

    A complaint is auto-routed when its top probability is at least the threshold. The threshold
    is the k-th largest top probability with k = round(rate * n), so the achieved rate equals the
    target up to ties.
    """
    top = np.sort(probs.max(axis=1))[::-1]
    k = int(round(target_rate * len(top)))
    if k <= 0:
        return float(np.nextafter(top[0], np.inf))
    return float(top[min(k, len(top)) - 1])


def baseline_route(probs: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """(auto flags, routed label index or -1) for top-1 routing above ``threshold``."""
    top = probs.max(axis=1)
    auto = top >= threshold
    return auto, np.where(auto, probs.argmax(axis=1), -1)
