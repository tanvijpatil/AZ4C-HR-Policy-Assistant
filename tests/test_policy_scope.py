import json

import pytest

from assistant import qa


@pytest.fixture
def policy(monkeypatch):
    handbook = (
        "### 4.2 Earned leave\nCarry forward up to 38 days.\n"
        "## Appendix A: Superseded policies\n"
        "### A.2 Earned leave carry-forward 2022\nCarry forward up to 24 days.\n"
    )
    monkeypatch.setattr(qa, "load_handbook", lambda: handbook)

    class Retriever:
        def retrieve(self, question, top_k):
            return [{"status": "current", "section_id": "4.2",
                     "heading": "Earned leave", "content": "Carry forward up to 38 days."}]

    monkeypatch.setattr(qa, "get_retriever", Retriever)

    def respond(answer, sources, included, excluded=""):
        def chat(messages, **kwargs):
            evidence = messages[-1]["content"].split("\n\nQUESTION:", 1)[0]
            assert all(value in evidence for value in included)
            if excluded:
                assert excluded not in evidence
            return json.dumps({"answer": answer, "sources": sources})

        monkeypatch.setattr(qa, "chat", chat)

    return respond


def test_explicit_historical_request_uses_only_superseded_evidence(policy):
    policy("24 days under the 2022 policy", [1], ["A.2", "24 days"], "38 days")
    assert qa.answer("What was the 2022 earned leave carry-forward limit?")["section"].startswith("A.2 ")


def test_current_request_excludes_superseded_evidence(policy):
    policy("38 days", [1], ["38 days"], "24 days")
    assert qa.answer("What is the current earned leave cap rather than the old 2022 rule?")["section"] == "4.2 Earned leave"


def test_unknown_historical_year_abstains(policy):
    assert qa.answer("What was the 2019 earned leave cap?") == {"answer": qa.FALLBACK, "section": None}


@pytest.mark.parametrize("refs,accepted", [([1, 2], True), ([1], False)])
def test_comparison_requires_evidence_from_both_periods(policy, refs, accepted):
    policy("38 days currently and 24 days under the 2022 policy", refs, ["38 days", "24 days"])
    result = qa.answer("Compare the current earned leave limit with the old 2022 limit.")
    assert (result["section"] == "4.2 Earned leave") is accepted
