import numpy as np
import pytest

from routeset.data import label_indices, score_matrix, split_indices
from routeset.queues import LABELS
from routeset.scorer import FakeLLMScorer
from routeset.synth import generate

SEED = 7


@pytest.fixture(scope="session")
def complaints():
    return generate(6000, SEED)


@pytest.fixture(scope="session")
def probs(complaints):
    return score_matrix(FakeLLMScorer(), complaints)


@pytest.fixture(scope="session")
def y(complaints):
    return label_indices(complaints)


@pytest.fixture(scope="session")
def split():
    return split_indices(6000, 2000, SEED)


@pytest.fixture(scope="session")
def fraud_idx():
    return LABELS.index("fraud")


def toy_probs(rows: list[list[float]]) -> np.ndarray:
    return np.array(rows, dtype=float)
