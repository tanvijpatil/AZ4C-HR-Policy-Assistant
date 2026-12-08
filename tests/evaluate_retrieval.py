import json
import sys
from pathlib import Path

# Add the project root to Python's module search path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.qa import load_handbook
from assistant.chunking import chunk_handbook
from assistant.retrieval import BM25Retriever
from assistant.vector_retrieval import VectorRetriever
from assistant.hybrid_retrieval import HybridRetriever

EVALUATION_FILE = ROOT / "tests" / "evaluation_questions.json"

AUDIT_QUESTIONS = [
    ("paraphrase", "How many days per week can employees work remotely?", "5.1"),
    ("paraphrase", "How much RAM does a software engineer's laptop have?", "9.1"),
    ("CL", "How many days of CL can I take per year?", "4.1"),
    ("EL", "How much EL can I roll over to next year?", "4.2"),
    ("WFH", "How many WFH days am I allowed each week?", "5.1"),
    ("typos", "How many casul leve days do I get annully?", "4.1"),
    ("typos", "What is the notce perod for a manger?", "8.1"),
    ("typos", "How much is the montly moble phone alowance?", "7.4"),
    ("multi-part", "How long is probation and what is its maximum extension?", "13.1"),
    ("noisy", "I'm asking for a colleague in another team and the portal is down: what is the notice period for a manager?", "8.1"),
]


def compare_normalization(retriever, questions):
    benchmark = [("benchmark", item["question"], item["section"]) for item in questions if item["section"]]
    for label, cases in (("Benchmark", benchmark), ("Audit variants", AUDIT_QUESTIONS)):
        counts = [0, 0, 0, 0]
        for category, question, expected in cases:
            before, after = [
                [chunk["section_id"] for chunk in retriever.retrieve(question, top_k=3, normalize_typos=enabled)]
                for enabled in (False, True)
            ]
            outcomes = [bool(before and before[0] == expected), expected in before,
                        bool(after and after[0] == expected), expected in after]
            counts = [count + hit for count, hit in zip(counts, outcomes)]
            if before != after or label == "Audit variants":
                print(f"{category}: {question} | expected {expected} | {before} -> {after}")
        print(f"{label} baseline Hit@1 {counts[0]}/{len(cases)}, Hit@3 {counts[1]}/{len(cases)}")
        print(f"{label} normalized Hit@1 {counts[2]}/{len(cases)}, Hit@3 {counts[3]}/{len(cases)}")



def evaluate_method(name, retriever, questions):
    """Calculate Hit@1 and Hit@3 for supported questions."""

    supported = [q for q in questions if q["section"] is not None]

    hit_at_1 = 0
    hit_at_3 = 0

    misses = []
    top1_errors = []

    for item in supported:
        expected = item["section"]

        results = retriever.retrieve(item["question"], top_k=3)
        retrieved_sections = [
            result["section_id"] for result in results
        ]

        # Check whether the correct section is ranked first.
        if retrieved_sections and retrieved_sections[0] == expected:
            hit_at_1 += 1
        else:
            top1_errors.append({
                "question": item["question"],
                "expected": expected,
                "actual_top1": (
                    retrieved_sections[0] if retrieved_sections else None
                )
            })

        # Check whether the correct section appears in the top three.
        if expected in retrieved_sections:
            hit_at_3 += 1
        else:
            misses.append({
                "question": item["question"],
                "expected": expected,
                "retrieved": retrieved_sections
            })

    total = len(supported)

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)
    print(f"Supported questions: {total}")
    print(f"Hit@1: {hit_at_1}/{total} ({hit_at_1 / total * 100:.1f}%)")
    print(f"Hit@3: {hit_at_3}/{total} ({hit_at_3 / total * 100:.1f}%)")

    if top1_errors:
        print("\nQuestions where the top-ranked section is incorrect:")
        for error in top1_errors:
            print(f"\nQuestion: {error['question']}")
            print(f"Expected: {error['expected']}")
            print(f"Actual top result: {error['actual_top1']}")

    if misses:
        print("\nQuestions where the correct section was not in the top 3:")
        for miss in misses:
            print(f"\nQuestion: {miss['question']}")
            print(f"Expected: {miss['expected']}")
            print(f"Retrieved: {miss['retrieved']}")


def main():
    with EVALUATION_FILE.open(encoding="utf-8") as file:
        questions = json.load(file)

    chunks = chunk_handbook(load_handbook())

    # Keep only current policies for a fair comparison.
    current_chunks = [
        chunk for chunk in chunks
        if chunk["status"] == "current"
    ]

    print(f"Total handbook chunks: {len(chunks)}")
    print(f"Current policy chunks: {len(current_chunks)}")
    print("\nBuilding retrievers...")

    bm25 = BM25Retriever(current_chunks)
    vector = VectorRetriever(current_chunks)
    hybrid = HybridRetriever(current_chunks)

    evaluate_method("BM25 RETRIEVAL", bm25, questions)
    evaluate_method("VECTOR RETRIEVAL", vector, questions)
    evaluate_method("HYBRID RETRIEVAL", hybrid, questions)
    compare_normalization(hybrid, questions)


if __name__ == "__main__":
    main()
