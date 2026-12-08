"""Calculate hotel caps from the handbook's labelled travel table and rule."""

import re
from decimal import Decimal


_GRADE = re.compile(r"\bg\d+\b", re.I)
_UPLIFT = re.compile(
    r"(?im)^In (.+?),\s+(?:the )?hotel limits[^.]*?are (\d+(?:\.\d+)?)% (higher|lower)\b"
)


def is_hotel_cap_question(question: str) -> bool:
    return bool(
        len({x.lower() for x in _GRADE.findall(question)}) == 1
        and re.search(r"\bhotel\b.*\b(?:limit|allowance|cap)\b", question, re.I)
        and not re.search(r"\band\s+(?:what|how|where|when|can|do|is)\b", question, re.I)
    )


def hotel_cap(question: str, chunks: list[dict]) -> tuple[str, str] | None:
    """Return the exact queried cap when grade, location and table are clear."""
    grade = _GRADE.search(question)
    if not grade or not is_hotel_cap_question(question):
        return None

    location = re.search(r"\bin\s+([a-z][a-z ]*?)(?=\s+(?:per|for|on)\b|[?.!,]|$)", question, re.I)
    city = location[1].strip().casefold() if location else ""
    for chunk in chunks:
        cells = [
            [cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in chunk["content"].splitlines() if line.strip().startswith("|")
        ]
        for header in cells:
            labels = [cell.casefold() for cell in header]
            if "grade" not in labels:
                continue
            columns = [i for i, label in enumerate(labels) if "hotel" in label and "limit" in label]
            if len(columns) != 1:
                continue
            grade_column, amount_column = labels.index("grade"), columns[0]
            rows = [row for row in cells if len(row) == len(header)
                    and row[grade_column].casefold() == grade[0].casefold()]
            if len(rows) != 1:
                continue
            amount = re.fullmatch(r"(₹)\s*([\d,]+(?:\.\d+)?)", rows[0][amount_column])
            if not amount:
                continue
            value = Decimal(amount[2].replace(",", ""))
            uplift = _UPLIFT.search(chunk["content"])
            places = re.split(r",\s*|\s+and\s+", uplift[1].casefold()) if uplift else []
            if city and city in places:
                change = Decimal(uplift[2]) / 100
                value *= 1 + change if uplift[3] == "higher" else 1 - change
            elif city and not re.search(rf"\b{re.escape(city)}\b", chunk["content"], re.I):
                # A different country's rate or an unidentified city is ambiguous.
                return None
            unit = " per night" if "per night" in labels[amount_column] else ""
            return f"{amount[1]}{value.normalize():,f}{unit}", f"{chunk['section_id']} {chunk['heading']}"
    return None
