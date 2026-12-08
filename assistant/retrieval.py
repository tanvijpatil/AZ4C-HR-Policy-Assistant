
import re

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


class BM25Retriever:
    """Retrieve relevant handbook sections using BM25."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks

        # Include heading and section ID to improve keyword matching.
        self.documents = [
            tokenize(
                f"{chunk['section_id']} "
                f"{chunk['heading']} "
                f"{chunk['content']}"
            )
            for chunk in chunks
        ]

        self.index = BM25Okapi(self.documents)

    def retrieve(self, question: str, top_k: int = 5) -> list[dict]:
        """Return the top-k handbook chunks for a question."""

        question_tokens = tokenize(question)

        scores = self.index.get_scores(question_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:
            chunk = self.chunks[index].copy()
            chunk["score"] = float(scores[index])
            results.append(chunk)

        return results
