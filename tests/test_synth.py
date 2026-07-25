import numpy as np
import pytest

from routeset.queues import PRIORS
from routeset.synth import add_typos, apportion, generate


def test_queue_counts_follow_the_priors_exactly(complaints):
    counts = {q: sum(c.queue == q for c in complaints) for q in PRIORS}
    assert counts["card_disputes"] == 1320
    assert counts["fees"] == 960
    assert counts["fraud"] == 240
    assert sum(counts.values()) == 6000


def test_typo_and_two_issue_shares(complaints):
    assert sum(c.typo for c in complaints) == 300  # 5%
    assert sum(c.two_issue for c in complaints) == 480  # 8%


def test_forty_percent_of_fraud_is_written_as_a_card_dispute(complaints):
    fraud = [c for c in complaints if c.queue == "fraud"]
    disguised = [c for c in fraud if c.disguised]
    assert len(disguised) == 96 and len(fraud) == 240
    assert all(not c.disguised for c in complaints if c.queue != "fraud")
    # The dispute phrase is intact except in the few typo'd documents.
    intact = [c for c in disguised if not c.typo]
    assert all("charge i don't recognise" in c.text.lower() for c in intact if not c.two_issue)


def test_ids_are_unique_and_texts_nonempty(complaints):
    assert len({c.id for c in complaints}) == 6000
    assert all(len(c.text) > 20 for c in complaints)


def test_same_seed_is_identical_and_other_seed_differs():
    a, b, c = generate(300, 3), generate(300, 3), generate(300, 4)
    assert a == b
    assert a != c


def test_typos_swap_letters_without_changing_length_or_letters():
    rng = np.random.default_rng(0)
    text = "I was locked out of online banking and the verification code never arrived"
    typo = add_typos(text, rng)
    assert typo != text
    assert len(typo) == len(text)
    assert sorted(typo) == sorted(text)


def test_two_issue_complaints_contain_a_second_issue(complaints):
    two = [c for c in complaints if c.two_issue]
    assert all("Separately," in c.text or c.typo for c in two)
    assert sum("Separately," in c.text for c in two) >= 0.9 * len(two)


@pytest.mark.parametrize("n", [10, 99, 6000])
def test_apportion_sums_to_n(n):
    counts = apportion(n, PRIORS)
    assert sum(counts.values()) == n
    assert np.allclose([counts[q] / n for q in PRIORS], list(PRIORS.values()), atol=0.1)
