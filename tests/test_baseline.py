import numpy as np

from routeset.baseline import baseline_route, threshold_for_rate


def test_threshold_gives_the_requested_auto_route_rate(probs):
    for rate in (0.3, 0.585, 0.78):
        t = threshold_for_rate(probs, rate)
        auto, _ = baseline_route(probs, t)
        assert abs(auto.mean() - rate) < 0.001


def test_routes_the_argmax_above_the_threshold_and_triages_the_rest():
    p = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]])
    auto, routed = baseline_route(p, 0.7)
    assert auto.tolist() == [True, False, True]
    assert routed.tolist() == [0, -1, 1]


def test_zero_rate_routes_nothing():
    p = np.array([[0.9, 0.1], [0.6, 0.4]])
    auto, _ = baseline_route(p, threshold_for_rate(p, 0.0))
    assert not auto.any()
