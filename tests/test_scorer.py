import math

import numpy as np

from routeset.evaluate import expected_calibration_error
from routeset.queues import LABELS
from routeset.scorer import (
    FakeLLMScorer,
    gumbel_noise,
    load_lexicon,
    ngrams,
    softmax,
    tokenize,
)


def test_probabilities_sum_to_one_within_1e_12(complaints):
    scorer = FakeLLMScorer()
    for c in complaints[:300]:
        probs = scorer.score(c.text, list(LABELS), doc_id=c.id)
        assert abs(sum(probs.values()) - 1.0) < 1e-12
        assert set(probs) == set(LABELS)
        assert all(p >= 0 for p in probs.values())


def test_output_for_a_doc_id_is_identical_across_calls_and_instances():
    text = "My bill payment of $40.00 shows payment pending for 4 days now."
    a = FakeLLMScorer().score(text, list(LABELS), doc_id="C-000123")
    b = FakeLLMScorer().score(text, list(LABELS), doc_id="C-000123")
    c = FakeLLMScorer().score(text, list(LABELS), doc_id="C-000124")
    assert a == b
    assert a != c


def test_label_order_does_not_change_scores():
    text = "I am locked out of online banking."
    fwd = FakeLLMScorer().score(text, list(LABELS), doc_id="x")
    rev = FakeLLMScorer().score(text, list(reversed(LABELS)), doc_id="x")
    assert fwd == rev


def test_raw_ece_on_the_test_split_is_above_005(probs, y, split):
    _, test = split
    assert expected_calibration_error(probs[test], y[test]) > 0.05


def test_scores_are_overconfident_mean_confidence_exceeds_accuracy(probs, y, split):
    _, test = split
    conf = probs[test].max(axis=1).mean()
    acc = (probs[test].argmax(axis=1) == y[test]).mean()
    assert conf > acc + 0.05


def test_lexicon_picks_the_right_queue_without_noise():
    scorer = FakeLLMScorer(noise_scale=0.0)
    cases = {
        "I am locked out of online banking and the password reset fails": "account_access",
        "The escrow account for my mortgage payment was raised": "mortgage_servicing",
        "My credit report has an inaccurate hard inquiry": "credit_reporting",
        "Someone was impersonating the bank, a scam and identity theft": "fraud",
        "I was charged twice by the merchant, I want a chargeback": "card_disputes",
    }
    for text, queue in cases.items():
        probs = scorer.score(text, list(LABELS), doc_id="d")
        assert max(probs, key=probs.get) == queue


def test_planted_confusion_dispute_vocabulary_beats_fraud_for_a_fraud_complaint():
    scorer = FakeLLMScorer(noise_scale=0.0)
    probs = scorer.score("There is a charge I don't recognise on my card.", list(LABELS), "d")
    assert max(probs, key=probs.get) == "card_disputes"
    assert probs["fraud"] < 0.05 * probs["card_disputes"]


def test_temperature_half_sharpens_the_distribution():
    base = [1.0, 0.0, -1.0]
    hot = softmax(base, 1.0)
    sharp = softmax(base, 0.5)
    assert max(sharp) > max(hot)
    assert math.isclose(sum(sharp), 1.0, abs_tol=1e-12)
    # Exactly: temperature 0.5 doubles the logits.
    assert np.allclose(sharp, softmax([2.0, 0.0, -2.0], 1.0))


def test_gumbel_noise_is_standard_gumbel_and_deterministic():
    draws = np.array([gumbel_noise(f"doc-{i}", "fees") for i in range(20000)])
    assert abs(draws.mean() - 0.5772) < 0.03  # Euler-Mascheroni
    assert abs(draws.std() - math.pi / math.sqrt(6)) < 0.04
    assert gumbel_noise("a", "b") == gumbel_noise("a", "b")


def test_a_typo_in_a_keyword_removes_its_weight():
    scorer = FakeLLMScorer()
    clean = scorer.logits("I am locked out of my account", list(LABELS))
    typo = scorer.logits("I am lcoked out of my account", list(LABELS))
    assert clean["account_access"] > typo["account_access"]


def test_lexicon_file_covers_every_queue_with_positive_weights():
    lexicon = load_lexicon()
    assert set(lexicon) == set(LABELS)
    assert all(w > 0 for entries in lexicon.values() for w in entries.values())
    assert (
        lexicon["card_disputes"]["charge i don't recognise"]
        > lexicon["fraud"]["charge i don't recognise"]
    )


def test_tokenize_and_ngrams_handle_apostrophes_and_hyphens():
    assert tokenize("Can’t log in; two-factor") == ["can't", "log", "in", "two", "factor"]
    assert "two factor" in ngrams(tokenize("two-factor"))


def test_top1_accuracy_is_realistic_not_trivial(probs, y):
    acc = (probs.argmax(axis=1) == y).mean()
    assert 0.78 < acc < 0.92
