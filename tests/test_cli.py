import json

import pytest
from typer.testing import CliRunner

from routeset.calibration import Calibration
from routeset.cli import app
from routeset.queues import LABELS

runner = CliRunner()


@pytest.fixture(scope="module")
def data_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("cli") / "complaints.jsonl"
    result = runner.invoke(app, ["seed", "--out", str(path), "--n", "1500", "--seed", "11"])
    assert result.exit_code == 0, result.output
    return path


def test_seed_writes_the_requested_number_of_complaints(data_file):
    lines = data_file.read_text().splitlines()
    assert len(lines) == 1500
    first = json.loads(lines[0])
    assert set(first) == {"id", "text", "queue", "typo", "two_issue", "disguised"}


def test_calibrate_saves_quantiles_and_lists_infinite_classes(data_file, tmp_path):
    out = tmp_path / "cal.json"
    result = runner.invoke(
        app,
        ["calibrate", "--data", str(data_file), "--mondrian", "--n-cal", "100", "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    cal = Calibration.load(out)
    assert cal.mondrian and cal.n_cal == 100
    assert "fraud" in cal.infinite_classes
    assert cal.quantiles["fraud"] is None
    assert "q = infinity" in result.output


def test_calibration_round_trips_into_an_identical_predictor(data_file, tmp_path, probs):
    out = tmp_path / "cal.json"
    result = runner.invoke(
        app,
        [
            "calibrate",
            "--data",
            str(data_file),
            "--method",
            "aps",
            "--n-cal",
            "800",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    pred = Calibration.load(out).predictor()
    assert pred.method == "aps" and not pred.mondrian
    assert pred.quantiles.shape == (9,)
    assert pred.predict_mask(probs[:50]).shape == (50, 9)


def test_route_auto_routes_a_clear_complaint_and_triages_a_dispute_lookalike(data_file, tmp_path):
    out = tmp_path / "cal.json"
    cal_result = runner.invoke(
        app,
        ["calibrate", "--data", str(data_file), "--mondrian", "--n-cal", "1000", "--out", str(out)],
    )
    assert cal_result.exit_code == 0, cal_result.output
    clear = runner.invoke(
        app,
        [
            "route",
            "I am locked out of online banking and the password reset email never comes.",
            "--calibration",
            str(out),
        ],
    )
    assert clear.exit_code == 0
    assert "AUTO-ROUTE to account_access" in clear.output
    lookalike = runner.invoke(
        app,
        [
            "route",
            "There is a charge I don't recognise from Pixel Hub for $212.40 on 3 May.",
            "--calibration",
            str(out),
        ],
    )
    assert "TRIAGE, candidates in order: card_disputes, fraud" in lookalike.output


def test_eval_writes_a_report(data_file, tmp_path):
    out = tmp_path / "report.md"
    result = runner.invoke(
        app, ["eval", "--data", str(data_file), "--n-cal", "500", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    text = out.read_text()
    assert text.startswith("# routeset evaluation")
    assert all(f"| {name} |" in text for name in LABELS)
    assert "Mondrian mean set size" in text


def test_eval_report_is_identical_across_runs(data_file, tmp_path):
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    for out in (a, b):
        runner.invoke(app, ["eval", "--data", str(data_file), "--n-cal", "500", "--out", str(out)])
    assert a.read_text() == b.read_text()


def test_same_seed_regenerates_identical_data_and_report(tmp_path):
    reports = []
    for i in range(2):
        d = tmp_path / f"run{i}"
        runner.invoke(app, ["seed", "--out", str(d / "c.jsonl"), "--n", "800", "--seed", "5"])
        runner.invoke(
            app, ["eval", "--data", str(d / "c.jsonl"), "--n-cal", "300", "--out", str(d / "r.md")]
        )
        reports.append((d / "c.jsonl").read_text() + (d / "r.md").read_text())
    assert reports[0] == reports[1]


def test_coverage_sim_prints_the_summary(data_file):
    result = runner.invoke(
        app, ["coverage-sim", "--data", str(data_file), "--splits", "5", "--n-cal", "500"]
    )
    assert result.exit_code == 0, result.output
    assert "Coverage over 5 random splits" in result.output
    assert "Fraud, Mondrian conformal" in result.output


def test_randomized_requires_aps(data_file, tmp_path):
    result = runner.invoke(
        app, ["calibrate", "--data", str(data_file), "--randomized", "--out", str(tmp_path / "x")]
    )
    assert result.exit_code != 0
