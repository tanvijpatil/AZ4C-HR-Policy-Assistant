import numpy as np
import pytest

from assistant import qa, vector_retrieval


@pytest.mark.parametrize("failure", [OSError("read failed"), RuntimeError("index failed")])
def test_retrieval_errors_abstain_and_log(monkeypatch, caplog, failure):
    def broken():
        raise failure

    monkeypatch.setattr(qa, "get_retriever", broken)
    assert qa.answer("What is the travel allowance?") == {"answer": qa.FALLBACK, "section": None}
    assert "could not load or search handbook evidence" in caplog.text


def test_model_reused_when_handbook_changes(monkeypatch):
    instances = []

    class Model:
        def __init__(self, *args, **kwargs):
            self.inputs = []
            instances.append(self)

        def encode(self, inputs, **kwargs):
            self.inputs.append(inputs)
            return np.ones((len(inputs), 2))

    monkeypatch.setattr(vector_retrieval, "SentenceTransformer", Model)
    vector_retrieval._embedding_model.cache_clear()
    qa._build_retriever.cache_clear()
    try:
        first = qa._build_retriever("### 1.1 Travel\nEmployees get 47 credits.")
        assert first is qa._build_retriever("### 1.1 Travel\nEmployees get 47 credits.")
        second = qa._build_retriever("### 1.1 Travel\nEmployees get 53 credits.")
        assert first is not second
        assert len(instances) == 1
        assert "47 credits" in instances[0].inputs[0][0]
        assert "53 credits" in instances[0].inputs[1][0]
    finally:
        qa._build_retriever.cache_clear()
        vector_retrieval._embedding_model.cache_clear()


def test_timeout_and_empty_evidence_abstain(monkeypatch, caplog):
    class Retriever:
        chunks = [{"section_id": "1.1", "heading": "Travel", "status": "current",
                   "content": "Travel allowance is 47 credits."}]

        def retrieve(self, question, top_k):
            return self.chunks

    retriever = Retriever()
    monkeypatch.setattr(qa, "get_retriever", lambda: retriever)
    calls = []

    def timeout(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("model request timed out")

    monkeypatch.setattr(qa, "chat", timeout)
    fallback = {"answer": qa.FALLBACK, "section": None}
    assert qa.answer("What is the travel allowance?") == fallback
    assert "timed out" in caplog.text
    retriever.chunks = []
    assert qa.answer("What is the travel allowance?") == fallback
    assert calls == [1]


def test_before_a_condition_does_not_select_historical_policies():
    assert qa._policy_scope("Can I take leave before my probation ends?") == "current"
