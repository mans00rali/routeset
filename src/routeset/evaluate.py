"""Evaluation of the conformal routers against the threshold baseline, with a Markdown report."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from routeset.baseline import baseline_route, threshold_for_rate
from routeset.conformal import ConformalPredictor
from routeset.queues import FRAUD, LABELS
from routeset.route import route_batch

ECE_BINS = 15


@dataclass
class RouterStats:
    name: str
    coverage: float
    class_coverage: np.ndarray
    mean_set_size: float
    class_mean_set_size: np.ndarray
    auto_rate: float
    auto_accuracy: float
    class_auto_n: np.ndarray  # auto-routed complaints per true class
    class_misroutes: np.ndarray  # of those, routed to a wrong queue
    threshold: float | None = None


@dataclass
class EvalResult:
    labels: tuple[str, ...]
    alpha: float
    method: str
    randomized: bool
    n_cal: int
    n_test: int
    class_test_n: np.ndarray
    class_cal_n: np.ndarray
    ece: float
    top1_accuracy: float
    marginal: RouterStats
    mondrian: RouterStats
    baseline_marginal: RouterStats
    baseline_mondrian: RouterStats
    mondrian_infinite: list[str]
    marginal_infinite: list[str]
    min_cal_points: int

    def fraud_index(self) -> int:
        return self.labels.index(FRAUD)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = ECE_BINS) -> float:
    """ECE of the top-label confidence with equal-width bins."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(ece)


def _per_class(values: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    out = np.full(k, np.nan)
    for c in range(k):
        sel = y == c
        if sel.any():
            out[c] = values[sel].mean()
    return out


def router_stats(
    name: str,
    mask: np.ndarray | None,
    auto: np.ndarray,
    routed: np.ndarray,
    y: np.ndarray,
    k: int,
    threshold: float | None = None,
) -> RouterStats:
    n = len(y)
    if mask is not None:
        covered = mask[np.arange(n), y].astype(float)
        sizes = mask.sum(axis=1).astype(float)
        coverage, class_cov = float(covered.mean()), _per_class(covered, y, k)
        mean_size, class_size = float(sizes.mean()), _per_class(sizes, y, k)
    else:  # top-1 baseline has no prediction set
        coverage, class_cov = float("nan"), np.full(k, np.nan)
        mean_size, class_size = float("nan"), np.full(k, np.nan)
    wrong = auto & (routed != y)
    class_auto_n = np.array([int((auto & (y == c)).sum()) for c in range(k)])
    class_mis = np.array([int((wrong & (y == c)).sum()) for c in range(k)])
    return RouterStats(
        name=name,
        coverage=coverage,
        class_coverage=class_cov,
        mean_set_size=mean_size,
        class_mean_set_size=class_size,
        auto_rate=float(auto.mean()),
        auto_accuracy=float((routed[auto] == y[auto]).mean()) if auto.any() else float("nan"),
        class_auto_n=class_auto_n,
        class_misroutes=class_mis,
        threshold=threshold,
    )


def evaluate(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.1,
    method: str = "lac",
    randomized: bool = False,
    seed: int = 7,
    labels: tuple[str, ...] = LABELS,
) -> EvalResult:
    k = len(labels)
    results: dict[str, tuple[ConformalPredictor, RouterStats]] = {}
    for name, mondrian in (("marginal", False), ("mondrian", True)):
        pred = ConformalPredictor(
            labels, alpha=alpha, method=method, randomized=randomized, mondrian=mondrian, seed=seed
        ).fit(probs_cal, y_cal)
        mask = pred.predict_mask(probs_test)
        auto, routed = route_batch(mask)
        results[name] = (pred, router_stats(name, mask, auto, routed, y_test, k))

    baselines = {}
    for name, (_, stats) in results.items():
        t = threshold_for_rate(probs_test, stats.auto_rate)
        auto, routed = baseline_route(probs_test, t)
        baselines[name] = router_stats(f"baseline@{name}", None, auto, routed, y_test, k, t)

    return EvalResult(
        labels=labels,
        alpha=alpha,
        method=method,
        randomized=randomized,
        n_cal=len(y_cal),
        n_test=len(y_test),
        class_test_n=np.bincount(y_test, minlength=k),
        class_cal_n=np.bincount(y_cal, minlength=k),
        ece=expected_calibration_error(probs_test, y_test),
        top1_accuracy=float((probs_test.argmax(axis=1) == y_test).mean()),
        marginal=results["marginal"][1],
        mondrian=results["mondrian"][1],
        baseline_marginal=baselines["marginal"],
        baseline_mondrian=baselines["mondrian"],
        mondrian_infinite=results["mondrian"][0].infinite_classes,
        marginal_infinite=results["marginal"][0].infinite_classes,
        min_cal_points=results["mondrian"][0].required_calibration_points(),
    )


def _f(x: float, digits: int = 3) -> str:
    return "n/a" if np.isnan(x) else f"{x:.{digits}f}"


def render_report(r: EvalResult) -> str:
    fi = r.fraud_index()
    method = r.method.upper() + (" (randomized)" if r.randomized else "")
    target = 1 - r.alpha
    lines = [
        "# routeset evaluation",
        "",
        f"- Score function: {method}; alpha = {r.alpha}; target coverage {target:.2f}",
        f"- Calibration complaints: {r.n_cal}; test complaints: {r.n_test}",
        f"- Raw top-1 accuracy: {_f(r.top1_accuracy)}; raw ECE ({ECE_BINS} bins): {_f(r.ece)}",
        "",
        "## Coverage and automation",
        "",
        "| Router | Coverage | Fraud coverage | Mean set size | Auto-route rate | "
        "Auto-route accuracy |",
        "|---|---|---|---|---|---|",
    ]
    for label, s in (
        ("Marginal conformal", r.marginal),
        ("Mondrian conformal", r.mondrian),
        ("Threshold baseline (rate of marginal)", r.baseline_marginal),
        ("Threshold baseline (rate of Mondrian)", r.baseline_mondrian),
    ):
        size = _f(s.mean_set_size)
        lines.append(
            f"| {label} | {_f(s.coverage)} | {_f(s.class_coverage[fi])} | {size} | "
            f"{_f(s.auto_rate)} | {_f(s.auto_accuracy)} |"
        )
    lines += [
        "",
        f"Marginal mean set size is {_f(r.marginal.mean_set_size)} and Mondrian mean set size is "
        f"{_f(r.mondrian.mean_set_size)}: per-class coverage costs "
        f"{_f(r.mondrian.mean_set_size - r.marginal.mean_set_size)} extra labels per complaint "
        f"and lowers the auto-route rate from {_f(r.marginal.auto_rate)} to "
        f"{_f(r.mondrian.auto_rate)}.",
        "",
        "## Per-queue results",
        "",
        "| Queue | Test n | Marginal coverage | Mondrian coverage | Marginal set size | "
        "Mondrian set size | Mondrian auto-route accuracy |",
        "|---|---|---|---|---|---|---|",
    ]
    for c, name in enumerate(r.labels):
        n_auto = r.mondrian.class_auto_n[c]
        acc = (n_auto - r.mondrian.class_misroutes[c]) / n_auto if n_auto else float("nan")
        lines.append(
            f"| {name} | {r.class_test_n[c]} | {_f(r.marginal.class_coverage[c])} | "
            f"{_f(r.mondrian.class_coverage[c])} | {_f(r.marginal.class_mean_set_size[c], 2)} | "
            f"{_f(r.mondrian.class_mean_set_size[c], 2)} | {_f(acc)} |"
        )
    lines += [
        "",
        "Auto-route accuracy is over complaints of that true queue that were auto-routed.",
        "",
        "## Misroutes of auto-routed complaints, by true queue",
        "",
        "| True queue | Marginal | Mondrian | Baseline (Mondrian rate) |",
        "|---|---|---|---|",
    ]
    for c, name in enumerate(r.labels):
        lines.append(
            f"| {name} | {r.marginal.class_misroutes[c]} | {r.mondrian.class_misroutes[c]} | "
            f"{r.baseline_mondrian.class_misroutes[c]} |"
        )
    lines += [
        "",
        f"Fraud complaints auto-routed to a wrong queue, at the Mondrian auto-route rate "
        f"{_f(r.mondrian.auto_rate)}: Mondrian conformal {r.mondrian.class_misroutes[fi]}, "
        f"threshold baseline {r.baseline_mondrian.class_misroutes[fi]} "
        f"(of {r.class_test_n[fi]} fraud complaints; baseline threshold "
        f"{_f(r.baseline_mondrian.threshold or float('nan'))}).",
        f"At the marginal auto-route rate {_f(r.marginal.auto_rate)}: marginal conformal "
        f"{r.marginal.class_misroutes[fi]}, threshold baseline "
        f"{r.baseline_marginal.class_misroutes[fi]}.",
        "",
        "## Calibration notes",
        "",
    ]
    if r.mondrian_infinite:
        lines.append(
            f"Classes with q = infinity under Mondrian (fewer than {r.min_cal_points} calibration "
            "points, always included in the set): " + ", ".join(r.mondrian_infinite) + "."
        )
    else:
        lines.append(
            f"No class has q = infinity under Mondrian: every queue has at least "
            f"{r.min_cal_points} calibration points "
            f"(smallest: {int(r.class_cal_n.min())})."
        )
    if r.marginal_infinite:
        lines.append("Marginal quantile is infinite: the calibration set is too small.")
    lines.append("")
    return "\n".join(lines)
