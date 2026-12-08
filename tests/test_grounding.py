"""Exercise source and response guards without calling Ollama."""

import json

import pytest

from assistant import qa
from assistant.chunking import chunk_handbook


@pytest.fixture
def model(monkeypatch):
    class Retriever:
        def retrieve(self, question, top_k):
            return [
                {"section_id": "1.1", "heading": "Travel", "status": "current",
                 "content": "Employees receive 47 credits per trip."},
                {"section_id": "A.1", "heading": "Travel (superseded)", "status": "superseded",
                 "content": "Employees receive 99 credits per trip."},
            ]

    monkeypatch.setattr(qa, "get_retriever", Retriever)

    def set_response(response):
        def chat(messages, **kwargs):
            assert messages[-1]["content"] == (
                "HANDBOOK:\n1.1 Travel\n[1] Employees receive 47 credits per trip."
                "\n\nQUESTION:\nWhat is the trip allowance?"
            )
            return response

        monkeypatch.setattr(qa, "chat", chat)

    return set_response


def test_policy_value_and_citation_come_from_current_evidence(model):
    model(json.dumps({
        "answer": "47 credits per trip.",
        "sources": [1],
    }))
    assert qa.answer("What is the trip allowance?") == {
        "answer": "47 credits per trip.",
        "section": "1.1 Travel",
    }


@pytest.mark.parametrize("response", [
    "invalid JSON",
    None,
    {"answer": "99 credits", "sources": []},
    {"answer": "99 credits", "sources": [2]},
    {"answer": "x" * 800, "sources": [1]},
    {"answer": "47 credits", "sources": [True]},
    {"answer": "No free bus.", "sources": [1]},
])
def test_invalid_answers_abstain(model, response):
    model(json.dumps(response) if isinstance(response, dict) else response)
    assert qa.answer("What is the trip allowance?") == {"answer": qa.FALLBACK, "section": None}


def test_chapter_boundary_keeps_intro_out_of_previous_section():
    handbook = (
        "## 1. Current\n### 1.1 Travel\nCurrent rule.\n"
        "## Appendix A: Superseded policies\nOld overview.\n### A.1 Travel\nOld rule.\n"
    )
    current, old = chunk_handbook(handbook)
    assert current["content"] == "Current rule."
    assert old["status"] == "superseded"


def test_handbook_override_refreshes_cached_index(tmp_path, monkeypatch):
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("### 1.1 Travel\n47 credits per trip.", encoding="utf-8")
    second.write_text("### 1.1 Travel\n53 credits per trip.", encoding="utf-8")
    monkeypatch.setattr(qa, "HybridRetriever", lambda chunks: chunks)
    qa._build_retriever.cache_clear()
    try:
        monkeypatch.setenv("HANDBOOK_PATH", str(first))
        first_index = qa.get_retriever()
        assert qa.get_retriever() is first_index
        monkeypatch.setenv("HANDBOOK_PATH", str(second))
        assert qa.get_retriever()[0]["content"] == "53 credits per trip."
    finally:
        qa._build_retriever.cache_clear()
