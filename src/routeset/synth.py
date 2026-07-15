"""Seeded synthetic complaint generator.

Properties (all exact counts for the requested size, apart from rounding):
- queue shares follow the priors in ``queues.py``;
- 5% of complaints contain typos, 8% raise a second issue (the label stays the primary one);
- 40% of fraud complaints are written in card-dispute vocabulary.
"""

from __future__ import annotations

import numpy as np

from routeset.data import Complaint
from routeset.queues import FRAUD, LABELS, PRIORS
from routeset.templates import (
    BRANCHES,
    CLEAR,
    CLOSERS,
    FRAUD_AS_DISPUTE,
    FRAUD_WEAK_CUES,
    MERCHANTS,
    MONTHS,
    OPENERS,
    PRODUCTS,
    VAGUE,
    VAGUE_SHARE,
)

TYPO_SHARE = 0.05
TWO_ISSUE_SHARE = 0.08
FRAUD_DISGUISED_SHARE = 0.40
FRAUD_WEAK_CUE_SHARE = 0.9


def apportion(n: int, shares: dict[str, float]) -> dict[str, int]:
    """Largest-remainder apportionment of ``n`` items to the shares."""
    raw = {k: n * v for k, v in shares.items()}
    counts = {k: int(np.floor(v)) for k, v in raw.items()}
    leftover = n - sum(counts.values())
    order = sorted(raw, key=lambda k: (raw[k] - counts[k], k), reverse=True)
    for k in order[:leftover]:
        counts[k] += 1
    return counts


def _pick(rng: np.random.Generator, pool: list[str]) -> str:
    return pool[int(rng.integers(len(pool)))]


def _slots(rng: np.random.Generator) -> dict[str, str]:
    day = int(rng.integers(1, 29))
    return {
        "merchant": _pick(rng, MERCHANTS),
        "amount": f"${int(rng.integers(8, 4000))}.{int(rng.integers(0, 100)):02d}",
        "date": f"{day} {_pick(rng, MONTHS)}",
        "month": _pick(rng, MONTHS),
        "product": _pick(rng, PRODUCTS),
        "branch": _pick(rng, BRANCHES),
        "days": str(int(rng.integers(2, 31))),
    }


def _sentence(rng: np.random.Generator, queue: str, slots: dict[str, str]) -> str:
    if rng.random() < VAGUE_SHARE:
        pool = VAGUE[queue]
    else:
        pool = CLEAR[queue]
    return _pick(rng, pool).format(**slots)


def add_typos(text: str, rng: np.random.Generator) -> str:
    """Swap two adjacent inner letters in 2-3 longer words."""
    words = text.split(" ")
    eligible = [i for i, w in enumerate(words) if len(w) >= 6 and w.isalpha()]
    if not eligible:
        return text
    k = min(len(eligible), int(rng.integers(2, 4)))
    for i in rng.choice(eligible, size=k, replace=False):
        w = words[int(i)]
        j = int(rng.integers(1, len(w) - 2))
        words[int(i)] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def _build_text(
    rng: np.random.Generator, queue: str, disguised: bool, two_issue: bool, typo: bool
) -> str:
    slots = _slots(rng)
    if disguised:
        body = _pick(rng, FRAUD_AS_DISPUTE).format(**slots)
        if rng.random() < FRAUD_WEAK_CUE_SHARE:
            body += _pick(rng, FRAUD_WEAK_CUES)
    else:
        body = _sentence(rng, queue, slots)
    if two_issue:
        other = _pick(rng, [q for q in LABELS if q != queue])
        body += " Separately, " + _pick(rng, CLEAR[other]).format(**_slots(rng))
    text = _pick(rng, OPENERS) + body + _pick(rng, CLOSERS).format(**slots)
    if typo:
        text = add_typos(text, rng)
    return text.strip()


def generate(n: int = 6000, seed: int = 7) -> list[Complaint]:
    rng = np.random.default_rng(seed)
    counts = apportion(n, PRIORS)
    queues = np.array([q for q in LABELS for _ in range(counts[q])])
    rng.shuffle(queues)

    typo_idx = set(rng.choice(n, size=round(TYPO_SHARE * n), replace=False).tolist())
    two_idx = set(rng.choice(n, size=round(TWO_ISSUE_SHARE * n), replace=False).tolist())
    fraud_idx = np.flatnonzero(queues == FRAUD)
    disguised_idx = set(
        rng.choice(fraud_idx, size=round(FRAUD_DISGUISED_SHARE * len(fraud_idx)), replace=False)
        .astype(int)
        .tolist()
    )

    out: list[Complaint] = []
    for i in range(n):
        queue = str(queues[i])
        disguised = i in disguised_idx
        two_issue = i in two_idx
        typo = i in typo_idx
        out.append(
            Complaint(
                id=f"C-{i + 1:06d}",
                text=_build_text(rng, queue, disguised, two_issue, typo),
                queue=queue,
                typo=typo,
                two_issue=two_issue,
                disguised=disguised,
            )
        )
    return out
