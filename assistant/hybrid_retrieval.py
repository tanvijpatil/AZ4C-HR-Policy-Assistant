import re
from collections import Counter
from difflib import SequenceMatcher

from assistant.retrieval import BM25Retriever
from assistant.vector_retrieval import VectorRetriever


class HybridRetriever:
    """Combine BM25 and vector retrieval using Reciprocal Rank Fusion."""

    def __init__(self, chunks: list[dict]):
        # Current policies only. Keep the original chunks unchanged
        # for experiments comparing retrieval methods.
        self.chunks = [
            chunk for chunk in chunks
            if chunk["status"] == "current"
        ]

        self.bm25 = BM25Retriever(self.chunks)
        self.vector = VectorRetriever(self.chunks)
        self.vocabulary = Counter(word for document in self.bm25.documents for word in document)

    def _normalize_typos(self, question: str) -> str:
        """Correct probable spelling noise while preserving isolated unknown terms."""
        corrections = {}
        for match in re.finditer(r"\b[a-zA-Z]{4,}\b", question):
            token = match[0].lower()
            if token in self.vocabulary or match[0].isupper():
                continue
            candidate = max(
                ((SequenceMatcher(None, token, word).ratio(), count, word)
                 for word, count in self.vocabulary.items()
                 if word.startswith(token[0]) and abs(len(word) - len(token)) <= 2),
                default=(0.0, 0, ""),
            )
            if candidate[0] >= 0.84:
                corrections[token] = candidate[2]
        if len(corrections) < 2:
            return question
        return re.sub(r"\b[a-zA-Z]+\b", lambda match: corrections.get(match[0].lower(), match[0]), question)

    def retrieve(self, question: str, top_k: int = 5, *, normalize_typos: bool = True) -> list[dict]:
        """Combine BM25 and vector rankings using RRF."""

        if normalize_typos:
            question = self._normalize_typos(question)
        bm25_results = self.bm25.retrieve(question, top_k=10)
        vector_results = self.vector.retrieve(question, top_k=10)

        scores = {}

        # Reciprocal Rank Fusion: 1 / (60 + rank)
        for rank, chunk in enumerate(bm25_results, start=1):
            section_id = chunk["section_id"]
            scores[section_id] = scores.get(section_id, 0) + 1 / (60 + rank)

        for rank, chunk in enumerate(vector_results, start=1):
            section_id = chunk["section_id"]
            scores[section_id] = scores.get(section_id, 0) + 1 / (60 + rank)

        ranked_sections = sorted(
            scores,
            key=lambda section_id: scores[section_id],
            reverse=True
        )

        chunk_lookup = {
            chunk["section_id"]: chunk for chunk in self.chunks
        }

        results = []

        for section_id in ranked_sections[:top_k]:
            chunk = chunk_lookup[section_id].copy()
            chunk["score"] = scores[section_id]
            results.append(chunk)

        return results
