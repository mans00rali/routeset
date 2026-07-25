import pytest

from routeset.queues import DEADLINES, FRAUD, LABELS, PRIORS, QUEUES


def test_nine_queues_with_unique_names():
    assert len(QUEUES) == 9
    assert len(set(LABELS)) == 9


def test_priors_match_the_brief_and_sum_to_one():
    assert PRIORS["card_disputes"] == pytest.approx(0.22)
    assert PRIORS["fraud"] == pytest.approx(0.04)
    assert sum(PRIORS.values()) == pytest.approx(1.0, abs=1e-12)


def test_fraud_has_the_tightest_deadline():
    assert DEADLINES[FRAUD] == min(DEADLINES.values())
    assert all(d > 0 for d in DEADLINES.values())
