import math

import numpy as np
import pytest

from routeset.conformal import (
    ConformalPredictor,
    aps_scores,
    conformal_quantile,
    lac_scores,
    quantile_rank,
)

ABC = ("a", "b", "c")
ROW = np.array([[0.6, 0.3, 0.1]])


def members(pred: ConformalPredictor, probs: np.ndarray) -> list[str]:
    return pred.predict_sets(probs)[0]


def test_quantile_rank_is_ceil_n_plus_1_times_1_minus_alpha():
    assert quantile_rank(19, 0.1) == 18
    assert quantile_rank(8, 0.1) == 9
    assert quantile_rank(99, 0.05) == 95
    assert quantile_rank(2000, 0.1) == 1801


def test_n19_alpha01_quantile_is_the_18th_smallest():
    scores = np.random.default_rng(0).permutation(np.arange(1, 20)) / 20.0
    assert conformal_quantile(scores, 0.1) == pytest.approx(18 / 20)


def test_n8_alpha01_quantile_is_infinite_and_the_full_set_is_returned():
    scores = np.linspace(0.1, 0.8, 8)
    assert math.isinf(conformal_quantile(scores, 0.1))
    probs = np.tile(ROW, (8, 1))
    y = np.zeros(8, dtype=int)
    pred = ConformalPredictor(ABC).fit(probs, y)
    assert math.isinf(pred.quantiles[0])
    assert members(pred, ROW) == ["a", "b", "c"]


def test_n9_is_the_smallest_finite_calibration_size_at_alpha_01():
    assert math.isfinite(conformal_quantile(np.arange(9) / 10.0, 0.1))
    assert ConformalPredictor(ABC, alpha=0.1).required_calibration_points() == 9
    assert ConformalPredictor(ABC, alpha=0.05).required_calibration_points() == 19


def test_lac_with_q_075_gives_a_b():
    pred = ConformalPredictor.with_quantile(ABC, "lac", 0.75)
    assert members(pred, ROW) == ["a", "b"]
    assert np.allclose(lac_scores(ROW), [[0.4, 0.7, 0.9]])


def test_nonrandomized_aps_with_q_085_gives_a_b():
    pred = ConformalPredictor.with_quantile(ABC, "aps", 0.85)
    assert members(pred, ROW) == ["a", "b"]


def test_nonrandomized_aps_with_q_05_gives_a():
    pred = ConformalPredictor.with_quantile(ABC, "aps", 0.5)
    assert members(pred, ROW) == ["a"]


def test_aps_score_is_the_mass_ranked_above_the_label():
    shuffled = np.array([[0.1, 0.6, 0.3]])
    assert np.allclose(aps_scores(shuffled), [[0.9, 0.0, 0.6]])


def test_randomized_aps_interpolates_inside_the_label_mass():
    half = aps_scores(ROW, np.array([0.5]))
    assert np.allclose(half, [[0.3, 0.6 + 0.15, 0.9 + 0.05]])
    assert np.allclose(aps_scores(ROW, np.array([0.0])), aps_scores(ROW))


def test_randomized_aps_can_return_an_empty_set():
    pred = ConformalPredictor.with_quantile(ABC, "aps", 0.1, randomized=True)
    pred.seed = 0
    probs = np.tile(ROW, (200, 1))
    sizes = pred.predict_mask(probs).sum(axis=1)
    assert (sizes == 0).any() and (sizes >= 1).any()


def test_randomization_is_seeded():
    probs = np.random.default_rng(1).dirichlet(np.ones(3), size=300)
    y = probs.argmax(axis=1)
    a = ConformalPredictor(ABC, method="aps", randomized=True, seed=5).fit(probs, y)
    b = ConformalPredictor(ABC, method="aps", randomized=True, seed=5).fit(probs, y)
    assert np.array_equal(a.predict_mask(probs), b.predict_mask(probs))
    assert a.quantiles[0] == b.quantiles[0]


def test_mondrian_computes_one_quantile_per_true_class():
    probs = np.array([[0.9, 0.1]] * 10 + [[0.55, 0.45]] * 10)
    y = np.array([0] * 10 + [1] * 10)
    marg = ConformalPredictor(("a", "b"), alpha=0.2).fit(probs, y)
    mond = ConformalPredictor(("a", "b"), alpha=0.2, mondrian=True).fit(probs, y)
    assert marg.quantiles[0] == marg.quantiles[1]
    assert mond.quantiles[0] == pytest.approx(0.1)  # 1 - 0.9 for class a
    assert mond.quantiles[1] == pytest.approx(0.55)  # 1 - 0.45 for class b
    # A class-a point needs p_a >= 0.9, a class-b point only p_b >= 0.45: the pooled quantile
    # (0.55) lets a in for this row, the per-class quantile does not.
    row = np.array([[0.55, 0.45]])
    assert members(marg, row) == ["a", "b"]
    assert members(mond, row) == ["b"]


def test_mondrian_class_with_too_few_points_is_always_included_and_listed():
    rng = np.random.default_rng(2)
    probs = rng.dirichlet(np.ones(3), size=60)
    y = np.array([0] * 30 + [1] * 25 + [2] * 5)  # class c has 5 points: rank 6 > 5
    pred = ConformalPredictor(ABC, alpha=0.1, mondrian=True).fit(probs, y)
    assert pred.infinite_classes == ["c"]
    assert pred.predict_mask(probs)[:, 2].all()
    assert pred.class_counts.tolist() == [30, 25, 5]


def test_class_with_no_calibration_points_is_infinite():
    probs = np.random.default_rng(3).dirichlet(np.ones(3), size=40)
    y = np.array([0] * 20 + [1] * 20)
    pred = ConformalPredictor(ABC, mondrian=True).fit(probs, y)
    assert pred.infinite_classes == ["c"]


def test_marginal_coverage_on_exchangeable_data_is_at_least_one_minus_alpha():
    rng = np.random.default_rng(4)
    hits = []
    for _ in range(200):
        z = rng.normal(size=(1200, 4)) + 1.5 * np.eye(4)[rng.integers(0, 4, 1200)]
        probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        y = rng.integers(0, 4, 1200)  # labels independent of scores: worst case for LAC
        pred = ConformalPredictor(("a", "b", "c", "d"), alpha=0.1).fit(probs[:200], y[:200])
        mask = pred.predict_mask(probs[200:])
        hits.append(mask[np.arange(1000), y[200:]].mean())
    assert 0.9 - 0.005 <= np.mean(hits) <= 0.9 + 0.01


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        ConformalPredictor(ABC, method="nope")
    with pytest.raises(ValueError):
        ConformalPredictor(ABC, alpha=1.5)
    with pytest.raises(ValueError):
        ConformalPredictor(ABC, method="lac", randomized=True)
    with pytest.raises(RuntimeError):
        ConformalPredictor(ABC).predict_mask(ROW)
