from collections import Counter

from assistant.hybrid_retrieval import HybridRetriever


def test_multiple_clear_typographical_errors_are_normalized():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.vocabulary = Counter({"casual": 8, "leave": 11, "annually": 2, "days": 3})
    assert retriever._normalize_typos("casul leve days annully") == "casual leave days annually"
    assert retriever._normalize_typos("casul leave days") == "casul leave days"
    assert retriever._normalize_typos("CL, EL, WFH and RAM") == "CL, EL, WFH and RAM"
