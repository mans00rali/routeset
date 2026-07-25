import numpy as np

from routeset.route import AUTO, TRIAGE, decide, route_batch

PROBS = {"card_disputes": 0.5, "fraud": 0.3, "fees": 0.2}


def test_singleton_is_auto_routed():
    d = decide(PROBS, ["card_disputes"])
    assert (d.action, d.queue, d.reason) == (AUTO, "card_disputes", "singleton")


def test_two_label_set_goes_to_triage_ordered_by_score():
    d = decide(PROBS, ["fraud", "card_disputes"])
    assert d.action == TRIAGE and d.queue is None and d.reason == "ambiguous"
    assert d.candidates == ("card_disputes", "fraud")


def test_equal_scores_are_ordered_by_earliest_deadline():
    tie = {"card_disputes": 0.4, "fraud": 0.4, "loans": 0.2}  # deadlines 10, 2, 15
    assert decide(tie, ["loans", "card_disputes", "fraud"]).candidates == (
        "fraud",
        "card_disputes",
        "loans",
    )


def test_empty_set_goes_to_triage_with_a_top_guess():
    d = decide(PROBS, [])
    assert d.action == TRIAGE and d.reason == "empty"
    assert d.candidates == () and d.top_guess == "card_disputes"


def test_route_batch_auto_routes_only_singletons():
    mask = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 0, 1]], dtype=bool)
    auto, routed = route_batch(mask)
    assert auto.tolist() == [True, False, False, True]
    assert routed.tolist() == [0, -1, -1, 2]
