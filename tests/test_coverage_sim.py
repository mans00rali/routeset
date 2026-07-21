import numpy as np
import pytest

from routeset import coverage_sim as sim


@pytest.fixture(scope="module")
def lac(probs, y):
    return sim.run(probs, y, splits=200, method="lac", seed=7)


@pytest.fixture(scope="module")
def aps(probs, y):
    return sim.run(probs, y, splits=200, method="aps", seed=7)


@pytest.mark.parametrize("name", ["lac", "aps"])
def test_mean_marginal_coverage_over_200_splits(request, name):
    r = request.getfixturevalue(name)
    assert len(r.marginal) == 200
    assert 0.895 <= r.marginal.mean() <= 0.906


def test_theoretical_band_is_one_minus_alpha_to_plus_one_over_n_plus_one(lac):
    assert lac.band == pytest.approx((0.9, 0.9 + 1 / 2001))


def test_marginal_conformal_does_not_hold_for_fraud_but_mondrian_does(lac, aps):
    assert lac.fraud_marginal.mean() < 0.80
    assert lac.fraud_mondrian.mean() >= 0.89
    assert aps.fraud_mondrian.mean() >= 0.89


def test_mondrian_fraud_coverage_averages_inside_its_own_band(lac):
    assert 0.9 - 0.01 <= lac.fraud_mondrian.mean() <= lac.fraud_band_upper + 0.01
    assert lac.fraud_band_upper == pytest.approx(0.9 + 1 / 83, abs=0.004)


def test_mondrian_costs_set_size(lac):
    assert lac.mondrian_set_size > lac.marginal_set_size


def test_split_to_split_spread_is_sampling_noise_not_bias(lac):
    # 4,000 test points and a random calibration set: the 5th-95th range straddles the band.
    p5, p95 = np.percentile(lac.marginal, [5, 95])
    assert p5 < lac.band[0] < lac.band[1] < p95


def test_simulation_is_deterministic_for_a_seed(probs, y):
    a = sim.run(probs, y, splits=10, seed=3)
    b = sim.run(probs, y, splits=10, seed=3)
    assert np.array_equal(a.marginal, b.marginal)
    assert sim.render(a) == sim.render(b)


def test_render_reports_mean_percentiles_and_band(lac):
    text = sim.render(lac)
    assert "Coverage over 200 random splits" in text
    assert f"{lac.marginal.mean():.4f}" in text
    assert "[0.9000, 0.9005]" in text
