"""Repeated random calibration/test splits: does coverage match the conformal guarantee?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from routeset.conformal import ConformalPredictor
from routeset.queues import FRAUD, LABELS


@dataclass
class CoverageSimResult:
    splits: int
    n_cal: int
    n_test: int
    alpha: float
    method: str
    band: tuple[float, float]
    marginal: np.ndarray  # per-split marginal coverage, marginal conformal
    fraud_marginal: np.ndarray  # per-split fraud coverage, marginal conformal
    fraud_mondrian: np.ndarray  # per-split fraud coverage, Mondrian conformal
    fraud_band_upper: float  # mean over splits of 1 - alpha + 1 / (n_fraud_cal + 1)
    marginal_set_size: float
    mondrian_set_size: float


def run(
    probs: np.ndarray,
    y: np.ndarray,
    splits: int = 200,
    n_cal: int = 2000,
    alpha: float = 0.1,
    method: str = "lac",
    randomized: bool = False,
    seed: int = 7,
    labels: tuple[str, ...] = LABELS,
) -> CoverageSimResult:
    n = len(y)
    fraud = labels.index(FRAUD)
    rng = np.random.default_rng(seed)
    marg, f_marg, f_mond = [], [], []
    f_upper, size_marg, size_mond = [], [], []
    for i in range(splits):
        perm = rng.permutation(n)
        cal, test = perm[:n_cal], perm[n_cal:]
        fraud_test = y[test] == fraud
        masks = {}
        for name, mondrian in (("marginal", False), ("mondrian", True)):
            pred = ConformalPredictor(
                labels,
                alpha=alpha,
                method=method,
                randomized=randomized,
                mondrian=mondrian,
                seed=seed + i,
            ).fit(probs[cal], y[cal])
            masks[name] = pred.predict_mask(probs[test])
            if mondrian:
                f_upper.append(1 - alpha + 1 / (int(pred.class_counts[fraud]) + 1))
        hit = {name: m[np.arange(len(test)), y[test]] for name, m in masks.items()}
        marg.append(hit["marginal"].mean())
        f_marg.append(hit["marginal"][fraud_test].mean())
        f_mond.append(hit["mondrian"][fraud_test].mean())
        size_marg.append(masks["marginal"].sum(axis=1).mean())
        size_mond.append(masks["mondrian"].sum(axis=1).mean())
    return CoverageSimResult(
        splits=splits,
        n_cal=n_cal,
        n_test=n - n_cal,
        alpha=alpha,
        method=method,
        band=(1 - alpha, 1 - alpha + 1 / (n_cal + 1)),
        marginal=np.array(marg),
        fraud_marginal=np.array(f_marg),
        fraud_mondrian=np.array(f_mond),
        fraud_band_upper=float(np.mean(f_upper)),
        marginal_set_size=float(np.mean(size_marg)),
        mondrian_set_size=float(np.mean(size_mond)),
    )


def render(r: CoverageSimResult) -> str:
    def row(name: str, v: np.ndarray, band: str) -> str:
        p5, p95 = np.percentile(v, [5, 95])
        return f"| {name} | {v.mean():.4f} | {p5:.3f} - {p95:.3f} | {band} |"

    lo, hi = r.band
    return "\n".join(
        [
            f"# Coverage over {r.splits} random splits",
            "",
            f"{r.method.upper()}, alpha = {r.alpha}, {r.n_cal} calibration and {r.n_test} test "
            "complaints per split.",
            "",
            "| Coverage | Mean | 5th - 95th percentile | Theoretical band |",
            "|---|---|---|---|",
            row("Marginal (all queues)", r.marginal, f"[{lo:.4f}, {hi:.4f}]"),
            row("Fraud, marginal conformal", r.fraud_marginal, f"[{lo:.4f}, {hi:.4f}] (not held)"),
            row(
                "Fraud, Mondrian conformal",
                r.fraud_mondrian,
                f"[{lo:.4f}, {r.fraud_band_upper:.4f}]",
            ),
            "",
            f"Mean set size: marginal {r.marginal_set_size:.3f}, Mondrian "
            f"{r.mondrian_set_size:.3f}.",
            "",
        ]
    )
