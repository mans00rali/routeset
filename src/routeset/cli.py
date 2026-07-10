"""Command line interface: seed, calibrate, route, eval, coverage-sim."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from routeset import coverage_sim as sim
from routeset.calibration import Calibration
from routeset.conformal import ConformalPredictor
from routeset.data import (
    label_indices,
    read_complaints,
    score_matrix,
    split_indices,
    write_complaints,
)
from routeset.evaluate import evaluate, render_report
from routeset.queues import DEADLINES, LABELS
from routeset.route import decide
from routeset.scorer import FakeLLMScorer, OpenAICompatScorer
from routeset.synth import generate

app = typer.Typer(add_completion=False, help="Conformal complaint routing.")
console = Console()

DEFAULT_DATA = Path("data/complaints.jsonl")

Data = Annotated[Path, typer.Option(help="Complaints file written by `seed`.")]
Alpha = Annotated[float, typer.Option(min=0.001, max=0.999, help="Miscoverage level.")]
NCal = Annotated[int, typer.Option(min=1, help="Calibration complaints; the rest are test.")]
Seed = Annotated[int, typer.Option(help="Seed for the calibration/test split.")]


class Method(StrEnum):
    lac = "lac"
    aps = "aps"


class ScorerKind(StrEnum):
    fake = "fake"
    openai = "openai"


MethodOpt = Annotated[Method, typer.Option(help="Nonconformity score.")]
Randomized = Annotated[bool, typer.Option("--randomized", help="Randomized APS (needs aps).")]


def _check_randomized(method: Method, randomized: bool) -> None:
    if randomized and method is not Method.aps:
        raise typer.BadParameter("--randomized needs --method aps")


@app.command()
def seed(
    out: Annotated[Path, typer.Option(help="Output JSON-lines file.")] = DEFAULT_DATA,
    n: Annotated[int, typer.Option(min=10, help="Number of complaints.")] = 6000,
    seed: Annotated[int, typer.Option(help="Generator seed.")] = 7,
) -> None:
    """Generate synthetic complaints."""
    complaints = generate(n=n, seed=seed)
    write_complaints(out, complaints)
    console.print(f"wrote {len(complaints)} complaints to {out}")


def _load_scored(data: Path, n_cal: int, seed: int):
    complaints = read_complaints(data)
    cal_idx, test_idx = split_indices(len(complaints), n_cal, seed)
    probs = score_matrix(FakeLLMScorer(), complaints)
    return probs, label_indices(complaints), cal_idx, test_idx


@app.command()
def calibrate(
    data: Data = DEFAULT_DATA,
    alpha: Alpha = 0.1,
    method: MethodOpt = Method.lac,
    mondrian: Annotated[bool, typer.Option("--mondrian", help="Per-class quantiles.")] = False,
    randomized: Randomized = False,
    n_cal: NCal = 2000,
    seed: Seed = 7,
    out: Annotated[Path, typer.Option(help="Where to save the quantiles.")] = Path(
        "calibration.json"
    ),
) -> None:
    """Fit conformal quantiles on the calibration split and save them."""
    _check_randomized(method, randomized)
    probs, y, cal_idx, _ = _load_scored(data, n_cal, seed)
    pred = ConformalPredictor(
        LABELS,
        alpha=alpha,
        method=method.value,
        randomized=randomized,
        mondrian=mondrian,
        seed=seed,
    ).fit(probs[cal_idx], y[cal_idx])
    Calibration.from_predictor(pred, n_cal=len(cal_idx)).save(out)
    table = Table(title=f"{method.value.upper()} quantiles, alpha={alpha}, n_cal={len(cal_idx)}")
    table.add_column("queue")
    table.add_column("calibration n", justify="right")
    table.add_column("q", justify="right")
    for name, q, c in zip(LABELS, pred.quantiles, pred.class_counts, strict=True):
        table.add_row(name, str(int(c)), "inf" if np.isinf(q) else f"{q:.4f}")
    console.print(table)
    if pred.infinite_classes:
        console.print("q = infinity (always included): " + ", ".join(pred.infinite_classes))
    console.print(f"saved {out}")


@app.command()
def route(
    text: Annotated[str, typer.Argument(help="Complaint text.")],
    calibration: Annotated[Path, typer.Option(help="File written by `calibrate`.")] = Path(
        "calibration.json"
    ),
    scorer: Annotated[ScorerKind, typer.Option(help="fake (offline) or openai.")] = ScorerKind.fake,
) -> None:
    """Score one complaint and show its prediction set and routing decision."""
    cal = Calibration.load(calibration)
    llm = FakeLLMScorer() if scorer is ScorerKind.fake else OpenAICompatScorer()
    doc_id = hashlib.sha256(text.encode()).hexdigest()
    probs = llm.score(text, list(LABELS), doc_id=doc_id)
    row = np.array([[probs[name] for name in LABELS]])
    pred = cal.predictor()
    pred.seed = int(doc_id[:8], 16)  # per-complaint randomization for randomized APS
    chosen = pred.predict_sets(row)[0]
    decision = decide(probs, chosen)
    table = Table(title="Label scores")
    table.add_column("queue")
    table.add_column("probability", justify="right")
    table.add_column("deadline (days)", justify="right")
    table.add_column("in set")
    for name in sorted(LABELS, key=lambda k: -probs[k]):
        in_set = "yes" if name in chosen else ""
        table.add_row(name, f"{probs[name]:.3f}", str(DEADLINES[name]), in_set)
    console.print(table)
    if decision.action == "auto":
        console.print(f"AUTO-ROUTE to {decision.queue}")
    elif decision.reason == "empty":
        console.print(f"TRIAGE (empty set); top guess {decision.top_guess}")
    else:
        console.print("TRIAGE, candidates in order: " + ", ".join(decision.candidates))


@app.command("eval")
def eval_(
    data: Data = DEFAULT_DATA,
    alpha: Alpha = 0.1,
    method: MethodOpt = Method.lac,
    randomized: Randomized = False,
    n_cal: NCal = 2000,
    seed: Seed = 7,
    out: Annotated[Path | None, typer.Option(help="Also write the Markdown report.")] = None,
) -> None:
    """Evaluate marginal and Mondrian routers against the threshold baseline."""
    _check_randomized(method, randomized)
    probs, y, cal_idx, test_idx = _load_scored(data, n_cal, seed)
    result = evaluate(
        probs[cal_idx],
        y[cal_idx],
        probs[test_idx],
        y[test_idx],
        alpha=alpha,
        method=method.value,
        randomized=randomized,
        seed=seed,
    )
    report = render_report(result)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
    typer.echo(report)


@app.command("coverage-sim")
def coverage_sim(
    data: Data = DEFAULT_DATA,
    splits: Annotated[int, typer.Option(min=1, help="Number of random splits.")] = 200,
    alpha: Alpha = 0.1,
    method: MethodOpt = Method.lac,
    randomized: Randomized = False,
    n_cal: NCal = 2000,
    seed: Seed = 7,
    out: Annotated[Path | None, typer.Option(help="Also write the Markdown summary.")] = None,
) -> None:
    """Compare coverage over repeated random splits with the theoretical band."""
    _check_randomized(method, randomized)
    complaints = read_complaints(data)
    probs = score_matrix(FakeLLMScorer(), complaints)
    result = sim.run(
        probs,
        label_indices(complaints),
        splits=splits,
        n_cal=n_cal,
        alpha=alpha,
        method=method.value,
        randomized=randomized,
        seed=seed,
    )
    text = sim.render(result)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    typer.echo(text)
