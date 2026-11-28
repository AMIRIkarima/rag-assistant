import logging
from types import SimpleNamespace

import pytest
from src import answer as answer_module


def make_llm(*outcomes):
    """Fake Mistral client: each call returns or raises the next outcome."""
    remaining = list(outcomes)
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        outcome = remaining.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        message = SimpleNamespace(content=outcome)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    return SimpleNamespace(chat=SimpleNamespace(complete=complete)), calls


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Retries must not slow the tests down."""
    monkeypatch.setattr(answer_module.time, "sleep", lambda seconds: None)


HITS = [
    ("LIGO detects gravitational waves.", {"source": "0711.3041", "page": 3, "title": "T1"}),
    ("It uses laser interferometry.", {"source": "0704.0943", "page": 7, "title": "T2"}),
]


def test_answer_returns_text_and_numbered_sources(monkeypatch):
    llm, calls = make_llm("LIGO detects waves [1].")
    monkeypatch.setattr(answer_module, "llm", llm)
    monkeypatch.setattr(answer_module, "retrieve", lambda q: HITS)

    result = answer_module.answer("What does LIGO do?")

    assert result["answer"] == "LIGO detects waves [1]."
    assert result["sources"][0] == {"ref": 1, "source": "0711.3041", "page": 3, "title": "T1"}
    assert result["sources"][1]["ref"] == 2
    prompt = calls[0]["messages"][1]["content"]
    assert "[1] (0711.3041, p.3)" in prompt
    assert "Question: What does LIGO do?" in prompt


def test_generate_retries_after_a_transient_failure(monkeypatch):
    llm, calls = make_llm(RuntimeError("rate limit"), "ok")
    monkeypatch.setattr(answer_module, "llm", llm)
    assert answer_module.generate("system", "user") == "ok"
    assert len(calls) == 2


def test_generate_gives_up_after_three_attempts(monkeypatch, caplog):
    llm, calls = make_llm(*[RuntimeError("down")] * 3)
    monkeypatch.setattr(answer_module, "llm", llm)
    with (
        caplog.at_level(logging.WARNING, logger="src.answer"),
        pytest.raises(RuntimeError, match="down"),
    ):
        answer_module.generate("system", "user")
    assert len(calls) == 3
    assert "failed after 3 attempts" in caplog.text


def test_refusal_is_logged_as_a_warning(monkeypatch, caplog):
    llm, _ = make_llm(answer_module.REFUSAL)
    monkeypatch.setattr(answer_module, "llm", llm)
    monkeypatch.setattr(answer_module, "retrieve", lambda q: HITS)
    with caplog.at_level(logging.WARNING, logger="src.answer"):
        result = answer_module.answer("Unrelated question")
    assert result["answer"] == answer_module.REFUSAL
    assert "refused" in caplog.text
