"""Evaluate final answers separately from retrieval on the research set."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.qa import FALLBACK, answer


def evaluate() -> None:
    items = json.loads(
        (ROOT / "tests" / "evaluation_questions.json").read_text(encoding="utf-8")
    )
    supported = sum(item["section"] is not None for item in items)
    unsupported = len(items) - supported
    facts = citations = correct = abstentions = missed = unsupported_claims = 0

    for item in items:
        result = answer(item["question"])
        fallback = result == {"answer": FALLBACK, "section": None}
        if item["section"] is None:
            passed = fallback
            abstentions += passed
            unsupported_claims += not passed
        else:
            normalized = re.sub(r"(?<=\d),(?=\d)", "", result["answer"]).lower()
            has_facts = not fallback and all(
                re.search(pattern, normalized) for pattern in item["expected_patterns"]
            )
            cites_section = (result["section"] or "").split(" ", 1)[0] == item["section"]
            facts += has_facts
            citations += cites_section
            passed = has_facts and cites_section
            correct += passed
            missed += fallback
        if not passed:
            print(f"{item['question']} -> {result}")

    print(f"Expected facts: {facts}/{supported}")
    print(f"Correct section: {citations}/{supported}")
    print(f"Expected facts and section: {correct}/{supported}")
    print(f"Supported questions declined: {missed}/{supported}")
    print(f"Incorrect supported responses other than fallback: {supported - correct - missed}")
    print(f"Correct abstentions: {abstentions}/{unsupported}")
    print(f"Answers to unsupported questions: {unsupported_claims}/{unsupported}")
    print(f"Overall checks passed: {correct + abstentions}/{len(items)}")


if __name__ == "__main__":
    evaluate()
