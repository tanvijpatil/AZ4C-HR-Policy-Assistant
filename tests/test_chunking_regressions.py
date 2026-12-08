import pytest

from assistant.chunking import chunk_handbook


def test_numbering_tables_and_chapter_boundaries():
    result = chunk_handbook(
        "## 2. Working time\n### 2.1 Parent\nParent text\n"
        "### 2.1.3 Nested: times and dates?\n| Day | Hours |\n|---|---|\n| A | B |\n"
        "### 2.2. Trailing dot\nA rule\n### 2.3 Empty\n\n"
        "## Appendix A: Superseded policies\nUnnumbered appendix intro\n"
        "### A.2.1. Older rule\nOld policy\n### A.3 Empty at end\n"
    )
    assert [item["section_id"] for item in result] == ["2.1", "2.1.3", "2.2", "A.2.1"]
    assert result[1]["heading"] == "Nested: times and dates?"
    assert result[1]["content"] == "| Day | Hours |\n|---|---|\n| A | B |"
    assert result[2]["content"] == "A rule"
    assert result[3]["status"] == "superseded"


def test_duplicate_canonical_ids_are_rejected():
    with pytest.raises(ValueError, match="Duplicate handbook section ID: A.2"):
        chunk_handbook("### a.2 First\nOne\n### A.2. Second\nTwo")
