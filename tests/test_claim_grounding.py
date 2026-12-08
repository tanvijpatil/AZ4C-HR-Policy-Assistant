import json

import pytest

from assistant import qa


@pytest.mark.parametrize("question,reply,refs", [
    ("How much is the G2 hotel limit?", "₹4,500", [2]),
    ("What is the Pune gym reimbursement?", "₹900", [3]),
    ("Does the company pay for gym memberships?", "Yes", [1]),
    ("How much is the G2 hotel limit?", "₹3,125", [1]),
])
def test_invalid_claims_are_rejected(question, reply, refs):
    sources = {
        1: ("6.2 Domestic travel", "G2 hotel limit ₹3,500 per night"),
        2: ("6.2 Domestic travel", "G3 hotel limit ₹4,500 per night"),
        3: ("6.2 Domestic travel", "G2 allowance ₹900 in Goa"),
    }
    result = qa._validated_answer(json.dumps({"answer": reply, "sources": refs}), sources, question=question)
    assert result == {"answer": qa.FALLBACK, "section": None}


@pytest.mark.parametrize("question,expected", [
    ("What is the G2 hotel limit in Mumbai?", "₹5,280 per night"),
    ("What is the G1 hotel limit in Mumbai?", "₹3,360 per night"),
    ("What is the G2 hotel limit in Pune?", "₹4,400 per night"),
    ("What is the G2 hotel limit in Paris?", qa.FALLBACK),
    ("What is the G9 hotel limit in Mumbai?", qa.FALLBACK),
])
def test_hotel_caps_use_the_right_grade_and_location(monkeypatch, question, expected):
    class Retriever:
        def retrieve(self, question, top_k):
            return [{
                "section_id": "6.2", "heading": "Domestic travel", "status": "current",
                "content": (
                    "Travel inside India.\n"
                    "| Grade | Hotel limit per night | Daily allowance |\n"
                    "| G1 | ₹2,800 | ₹600 |\n| G2 | ₹4,400 | ₹900 |\n"
                    "In Mumbai, Delhi and Bengaluru, the hotel limits above are 20% higher.\n"
                    "See the example for a trip to Pune."
                ),
            }]

    monkeypatch.setattr(qa, "get_retriever", Retriever)
    monkeypatch.setattr(qa, "chat", lambda *args, **kwargs: pytest.fail("expected a deterministic cap"))
    result = qa.answer(question)
    assert result["answer"] == expected
    assert result["section"] == (None if expected == qa.FALLBACK else "6.2 Domestic travel")
