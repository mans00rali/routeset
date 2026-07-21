import json
import logging
import os

import httpx
import pytest

from routeset.queues import LABELS
from routeset.scorer import OpenAICompatScorer


def make(handler, **kwargs) -> OpenAICompatScorer:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatScorer(
        base_url="http://llm.test/v1", api_key="k", model="m", client=client, **kwargs
    )


def reply(content: str):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return handler


def test_valid_json_is_renormalized():
    scorer = make(reply(json.dumps({"fraud": 6, "fees": 3, "loans": 1})))
    probs = scorer.score("text", list(LABELS))
    assert probs["fraud"] == pytest.approx(0.6)
    assert probs["fees"] == pytest.approx(0.3)
    assert probs["card_disputes"] == 0.0
    assert sum(probs.values()) == pytest.approx(1.0)


def test_fenced_json_is_accepted():
    scorer = make(reply('```json\n{"fraud": 0.5, "fees": 0.5}\n```'))
    assert scorer.score("text", list(LABELS))["fees"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "content",
    ["not json at all", "[1, 2, 3]", '{"fraud": -1}', '{"fraud": "high"}', "{}"],
)
def test_unusable_replies_fall_back_to_uniform_and_log(content, caplog):
    scorer = make(reply(content))
    with caplog.at_level(logging.WARNING, logger="routeset.scorer"):
        probs = scorer.score("text", list(LABELS))
    assert all(p == pytest.approx(1 / 9) for p in probs.values())
    assert "using uniform scores" in caplog.text


def test_http_errors_fall_back_to_uniform(caplog):
    scorer = make(lambda request: httpx.Response(500, json={"error": "boom"}))
    with caplog.at_level(logging.WARNING, logger="routeset.scorer"):
        probs = scorer.score("text", list(LABELS))
    assert probs == {label: 1 / 9 for label in LABELS}


def test_request_carries_model_key_and_complaint():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"fees": 1}'}}]})

    make(handler).score("my fee is wrong", list(LABELS))
    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "m"
    assert "my fee is wrong" in seen["body"]["messages"][1]["content"]


def test_configuration_comes_from_environment(monkeypatch):
    monkeypatch.setenv("ROUTESET_LLM_BASE_URL", "http://env.test/v1/")
    monkeypatch.setenv("ROUTESET_LLM_API_KEY", "secret")
    monkeypatch.setenv("ROUTESET_LLM_MODEL", "env-model")
    scorer = OpenAICompatScorer()
    assert scorer.base_url == "http://env.test/v1"
    assert scorer.model == "env-model"


def test_missing_configuration_is_an_error(monkeypatch):
    monkeypatch.delenv("ROUTESET_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("ROUTESET_LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="ROUTESET_LLM_BASE_URL"):
        OpenAICompatScorer()


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("ROUTESET_LIVE") != "1", reason="set ROUTESET_LIVE=1")
def test_live_endpoint_returns_a_distribution():
    probs = OpenAICompatScorer().score(
        "I am locked out of online banking and the password reset fails.", list(LABELS)
    )
    assert sum(probs.values()) == pytest.approx(1.0)
