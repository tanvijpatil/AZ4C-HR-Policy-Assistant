from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def _embedding_model() -> SentenceTransformer:
    """Load shared model weights lazily, independently of any handbook."""
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


class VectorRetriever:
    """Retrieve handbook sections using semantic similarity."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks

        # Load a small sentence embedding model on CPU.
        self.model = _embedding_model()

        # Combine section metadata and content for better retrieval.
        self.documents = [
            (
                f"Section {chunk['section_id']}: "
                f"{chunk['heading']}\n"
                f"{chunk['content']}"
            )
            for chunk in chunks
        ]

        # Convert handbook sections into embeddings.
        self.embeddings = self.model.encode(
            self.documents,
            normalize_embeddings=True,
            show_progress_bar=True
        )

    def retrieve(self, question: str, top_k: int = 5) -> list[dict]:
        """Return the most semantically similar handbook sections."""

        question_embedding = self.model.encode(
            [question],
            normalize_embeddings=True
        )[0]

        scores = np.dot(self.embeddings, question_embedding)

        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in ranked_indices:
            chunk = self.chunks[int(index)].copy()
            chunk["score"] = float(scores[index])
            results.append(chunk)

        return results
