import json

import pytest

from assistant import qa


SOURCES = {1: ("8.1 Probation", "Probation lasts 4 months and can be extended by 2 weeks.")}


@pytest.mark.parametrize("raw", [
    '{"answer":"4 months","answer":"2 weeks","sources":[1]}',
    '{"answer":"4 months","sources":[8.1]}',
    '{"answer":"4 weeks","sources":[1]}',
    '{"answer":"4 months","sources":[1]} trailing',
])
def test_invalid_schema_and_wrong_units_abstain(raw):
    assert qa._validated_answer(raw, SOURCES, question="How long is probation?")["section"] is None


def test_units_restored_from_matching_evidence():
    result = qa._validated_answer('{"answer":"4","sources":[1]}', SOURCES,
                                  question="How long is probation?")
    assert result["answer"] == "4 months"


def test_multi_part_output_requires_two_clauses():
    question = "How long is probation and what is its maximum extension?"
    for text, expected in (("4 months", None), ("4 months, up to 2 weeks", "8.1 Probation")):
        response = json.dumps({"answer": text, "sources": [1]})
        assert qa._validated_answer(response, SOURCES, question=question)["section"] == expected


@pytest.mark.parametrize("second,expected", [
    ('{"answer":"4","sources":[1]}', "8.1 Probation"),
    ('{"answer":"4","sources":[999]}', None),
    ("again malformed", None),
])
def test_at_most_one_formatting_retry(monkeypatch, second, expected):
    class Retriever:
        def retrieve(self, question, top_k):
            return [{"section_id": "8.1", "heading": "Probation",
                     "content": SOURCES[1][1], "status": "current"}]

    monkeypatch.setattr(qa, "get_retriever", Retriever)
    replies = iter(['{"answer":"4","sources":[8.1]}', second])
    calls = []

    def chat(messages, **kwargs):
        calls.append(messages)
        return next(replies)

    monkeypatch.setattr(qa, "chat", chat)
    assert qa.answer("How long is probation?")["section"] == expected
    assert len(calls) == 2
    assert calls[0][1] == calls[1][1]
