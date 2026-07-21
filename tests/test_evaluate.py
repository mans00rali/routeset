import numpy as np
import pytest

from routeset.evaluate import (
    evaluate,
    expected_calibration_error,
    render_report,
    router_stats,
)
from routeset.queues import LABELS


@pytest.fixture(scope="module")
def results(probs, y, split):
    cal, test = split
    return {
        m: evaluate(probs[cal], y[cal], probs[test], y[test], method=m, seed=7)
        for m in ("lac", "aps")
    }


def test_ece_matches_a_hand_computed_value():
    p = np.array([[0.9, 0.1], [0.6, 0.4]])
    y = np.array([0, 1])
    # Bin of 0.9: accuracy 1, gap 0.1, weight 1/2. Bin of 0.6: accuracy 0, gap 0.6, weight 1/2.
    assert expected_calibration_error(p, y) == pytest.approx(0.35)


def test_ece_of_perfectly_calibrated_scores_is_zero():
    p = np.array([[1.0, 0.0]] * 5)
    assert expected_calibration_error(p, np.zeros(5, dtype=int)) == pytest.approx(0.0)


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_marginal_test_coverage_is_in_088_092(results, method):
    r = results[method]
    assert 0.88 <= r.marginal.coverage <= 0.92


def test_marginal_lac_undercovers_fraud(results, fraud_idx):
    assert results["lac"].marginal.class_coverage[fraud_idx] < 0.80


def test_mondrian_restores_fraud_coverage_at_the_default_split(results, fraud_idx):
    for r in results.values():
        assert r.mondrian.class_coverage[fraud_idx] >= 0.85


def test_mondrian_pays_with_larger_sets_and_fewer_auto_routes(results):
    r = results["lac"]
    assert r.mondrian.mean_set_size > r.marginal.mean_set_size
    assert r.mondrian.auto_rate < r.marginal.auto_rate


def test_mondrian_auto_routes_no_more_wrong_fraud_than_the_threshold_baseline(results, fraud_idx):
    for r in results.values():
        assert r.baseline_mondrian.auto_rate == pytest.approx(r.mondrian.auto_rate, abs=0.001)
        assert (
            r.mondrian.class_misroutes[fraud_idx] <= r.baseline_mondrian.class_misroutes[fraud_idx]
        )


def test_mondrian_coverage_is_near_target_for_every_queue(results):
    cov = results["lac"].mondrian.class_coverage
    assert (cov > 0.83).all(), dict(zip(LABELS, cov.round(3), strict=True))


def test_auto_route_accuracy_is_consistent_with_the_misroute_counts(results):
    s = results["lac"].mondrian
    n_auto = int(s.class_auto_n.sum())
    wrong = int(s.class_misroutes.sum())
    assert s.auto_accuracy == pytest.approx(1 - wrong / n_auto)
    assert s.auto_rate == pytest.approx(n_auto / results["lac"].n_test)


def test_report_states_both_set_sizes_both_fraud_counts_and_ece(results):
    r = results["lac"]
    text = render_report(r)
    assert f"Marginal mean set size is {r.marginal.mean_set_size:.3f}" in text
    assert f"Mondrian mean set size is {r.mondrian.mean_set_size:.3f}" in text
    assert f"Mondrian conformal {r.mondrian.class_misroutes[-1]}, threshold baseline" in text
    assert f"{r.baseline_mondrian.class_misroutes[-1]} (of" in text
    assert f"raw ECE (15 bins): {r.ece:.3f}" in text
    assert "| fraud | 158 |" in text


def test_report_is_identical_for_the_same_inputs(probs, y, split):
    cal, test = split
    a = render_report(evaluate(probs[cal], y[cal], probs[test], y[test]))
    b = render_report(evaluate(probs[cal], y[cal], probs[test], y[test]))
    assert a == b


def test_small_calibration_set_lists_infinite_classes_in_the_report(probs, y):
    idx = np.arange(150)  # some queues have fewer than 9 calibration points
    r = evaluate(probs[idx], y[idx], probs[3000:], y[3000:])
    counts = np.bincount(y[idx], minlength=len(LABELS))
    expected = [LABELS[c] for c in range(len(LABELS)) if counts[c] < r.min_cal_points]
    assert expected and r.mondrian_infinite == expected
    text = render_report(r)
    assert "q = infinity under Mondrian" in text
    assert expected[0] in text.split("q = infinity under Mondrian")[1]
    for name in expected:  # an infinite quantile always includes the class
        assert r.mondrian.class_coverage[LABELS.index(name)] == pytest.approx(1.0)


def test_baseline_router_stats_have_no_set_statistics():
    p = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7]])
    y = np.array([0, 1, 1])
    auto = np.array([True, False, True])
    routed = np.array([0, -1, 1])
    s = router_stats("b", None, auto, routed, y, 2)
    assert np.isnan(s.coverage) and np.isnan(s.mean_set_size)
    assert s.auto_accuracy == 1.0
    assert p.shape[0] == 3
