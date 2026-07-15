"""Label scorers: an offline deterministic fake and an OpenAI-compatible HTTP adapter."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from functools import lru_cache
from importlib import resources
from typing import Protocol

import httpx
import yaml

logger = logging.getLogger("routeset.scorer")

TEMPERATURE = 0.5
NOISE_SCALE = 0.7
_TOKEN = re.compile(r"[a-z0-9']+")
_MAX_NGRAM = 4


class LabelScorer(Protocol):
    def score(self, text: str, labels: list[str], doc_id: str | None = None) -> dict[str, float]:
        """Return a probability for every label; the values sum to 1."""
        ...


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("’", "'"))


def ngrams(tokens: list[str], max_n: int = _MAX_NGRAM) -> set[str]:
    out: set[str] = set()
    for n in range(1, max_n + 1):
        for i in range(len(tokens) - n + 1):
            out.add(" ".join(tokens[i : i + n]))
    return out


@lru_cache(maxsize=1)
def load_lexicon() -> dict[str, dict[str, float]]:
    raw = resources.files("routeset").joinpath("lexicon.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    return {
        q: {str(p).lower(): float(w) for p, w in entries.items()} for q, entries in data.items()
    }


def softmax(logits: list[float], temperature: float) -> list[float]:
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def gumbel_noise(doc_id: str, label: str) -> float:
    """Deterministic standard Gumbel draw keyed by sha256 of the document id and label."""
    digest = hashlib.sha256(f"{doc_id}\x1f{label}".encode()).digest()
    u = (int.from_bytes(digest[:8], "big") + 0.5) / 2**64
    return -math.log(-math.log(u))


class FakeLLMScorer:
    """Deterministic stand-in for an LLM.

    Log-odds per queue come from a fixed keyword lexicon, per-document Gumbel noise is added, and
    the result goes through a softmax at temperature 0.5. Sharpening by 1 / 0.5 is the planted
    overconfidence. The lexicon scores "a charge I don't recognise" as card_disputes, which is
    the planted confusion for fraud written in dispute vocabulary.
    """

    def __init__(
        self,
        lexicon: dict[str, dict[str, float]] | None = None,
        temperature: float = TEMPERATURE,
        noise_scale: float = NOISE_SCALE,
    ) -> None:
        self.lexicon = lexicon if lexicon is not None else load_lexicon()
        self.temperature = temperature
        self.noise_scale = noise_scale

    def logits(self, text: str, labels: list[str]) -> dict[str, float]:
        grams = ngrams(tokenize(text))
        return {
            label: sum(w for phrase, w in self.lexicon.get(label, {}).items() if phrase in grams)
            for label in labels
        }

    def score(self, text: str, labels: list[str], doc_id: str | None = None) -> dict[str, float]:
        key = doc_id if doc_id is not None else hashlib.sha256(text.encode()).hexdigest()
        base = self.logits(text, labels)
        noisy = [base[label] + self.noise_scale * gumbel_noise(key, label) for label in labels]
        return dict(zip(labels, softmax(noisy, self.temperature), strict=True))


_SYSTEM_PROMPT = (
    "You route bank complaints into queues. Reply with one JSON object that maps every queue "
    "name to a probability that the complaint belongs there. The probabilities must sum to 1. "
    "Return JSON only."
)


class OpenAICompatScorer:
    """Asks an OpenAI-compatible chat endpoint for label probabilities and renormalizes them.

    Configured by ROUTESET_LLM_BASE_URL, ROUTESET_LLM_API_KEY and ROUTESET_LLM_MODEL. Invalid
    JSON is logged and replaced by a uniform distribution, which conformal prediction then
    treats as maximally uncertain.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("ROUTESET_LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("ROUTESET_LLM_API_KEY", "")
        self.model = model or os.environ.get("ROUTESET_LLM_MODEL", "")
        if not self.base_url or not self.model:
            raise ValueError("set ROUTESET_LLM_BASE_URL and ROUTESET_LLM_MODEL")
        self.client = client or httpx.Client(timeout=timeout)

    def _request(self, text: str, labels: list[str]) -> str:
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": f"Queues: {', '.join(labels)}\nComplaint: {text}"},
                ],
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    @staticmethod
    def parse(content: str, labels: list[str]) -> dict[str, float]:
        """Parse a JSON reply into normalized probabilities; raises ValueError if unusable."""
        stripped = content.strip()
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped)
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("reply is not a JSON object")
        values = []
        for label in labels:
            v = raw.get(label, 0.0)
            if (
                isinstance(v, bool)
                or not isinstance(v, int | float)
                or v < 0
                or not math.isfinite(v)
            ):
                raise ValueError(f"bad probability for {label!r}: {v!r}")
            values.append(float(v))
        total = sum(values)
        if total <= 0:
            raise ValueError("probabilities sum to zero")
        return {label: v / total for label, v in zip(labels, values, strict=True)}

    def score(self, text: str, labels: list[str], doc_id: str | None = None) -> dict[str, float]:
        try:
            return self.parse(self._request(text, labels), labels)
        except (ValueError, KeyError, IndexError, httpx.HTTPError) as exc:
            logger.warning("scorer failed, using uniform scores: %s", exc)
            return {label: 1 / len(labels) for label in labels}
