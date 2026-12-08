
import re


def chunk_handbook(text: str) -> list[dict]:
    """
    Split handbook Markdown into section-based chunks.

    Each chunk preserves its section number, heading,
    chapter, policy status, and content.
    """

    chunks = []
    section_ids = set()

    current_chapter = None
    current_chunk = None

    for line in text.splitlines():

        # Identify chapter headings, such as:
        # ## 4. Kinds of leave
        chapter_match = re.match(r"^##\s+(.+)$", line)

        if chapter_match:
            if current_chunk is not None:
                current_chunk["content"] = "\n".join(current_chunk["content"]).strip()
                chunks.append(current_chunk)
                current_chunk = None
            current_chapter = chapter_match.group(1).strip()

        # Identify section headings, such as:
        # ### 4.2 Earned leave
        section_match = re.match(r"^###\s+(.+)$", line)

        if section_match:

            # Save the previous section
            if current_chunk is not None:
                current_chunk["content"] = "\n".join(
                    current_chunk["content"]
                ).strip()

                chunks.append(current_chunk)

            heading = section_match.group(1).strip()

            # Extract section number
            number_match = re.match(
                r"^((?:[A-Z]\.)?\d+(?:\.\d+)*)\.?\s+(.+)$",
                heading,
                re.I,
            )

            if not number_match:
                current_chunk = None
                continue

            section_id = number_match.group(1).upper()
            if section_id in section_ids:
                raise ValueError(f"Duplicate handbook section ID: {section_id}")
            section_ids.add(section_id)
            title = number_match.group(2)

            # Identify superseded policies
            status = (
                "superseded"
                if "superseded" in f"{current_chapter or ''} {title}".lower()
                else "current"
            )

            current_chunk = {
                "section_id": section_id,
                "heading": title,
                "chapter": current_chapter,
                "status": status,
                "content": []
            }

        elif current_chunk is not None:
            # Add content to the current section
            current_chunk["content"].append(line)

    # Save the final section
    if current_chunk is not None:
        current_chunk["content"] = "\n".join(
            current_chunk["content"]
        ).strip()

        chunks.append(current_chunk)

    return [chunk for chunk in chunks if chunk["content"]]
