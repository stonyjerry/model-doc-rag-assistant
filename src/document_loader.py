# src/document_loader.py

from pathlib import Path
from typing import List, Dict


def load_markdown_sections(file_path: str) -> List[Dict[str, str]]:
    """
    Load a markdown document and split it into chunks by level-2 headings.

    Example markdown structure:

    # Document Title

    ## Section A
    Text...

    ## Section B
    Text...

    Returns:
        [
            {"id": "DOC-001", "title": "Section A", "text": "..."},
            {"id": "DOC-002", "title": "Section B", "text": "..."},
        ]
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Markdown file not found: {file_path}")

    content = path.read_text(encoding="utf-8")

    chunks = []
    current_title = None
    current_lines = []

    for line in content.splitlines():
        stripped = line.strip()

        # Skip top-level document title
        if stripped.startswith("# ") and not stripped.startswith("## "):
            continue

        # Level-2 heading starts a new chunk
        if stripped.startswith("## "):
            if current_title is not None:
                chunk_text = "\n".join(current_lines).strip()
                if chunk_text:
                    chunks.append(
                        {
                            "id": f"DOC-{len(chunks) + 1:03d}",
                            "title": current_title,
                            "text": chunk_text,
                        }
                    )

            current_title = stripped.replace("## ", "", 1).strip()
            current_lines = []
        else:
            if current_title is not None:
                current_lines.append(line)

    # Save final section
    if current_title is not None:
        chunk_text = "\n".join(current_lines).strip()
        if chunk_text:
            chunks.append(
                {
                    "id": f"DOC-{len(chunks) + 1:03d}",
                    "title": current_title,
                    "text": chunk_text,
                }
            )

    return chunks


def print_chunks(chunks: List[Dict[str, str]]) -> None:
    """
    Print loaded chunks for debugging.
    """
    for chunk in chunks:
        print("=" * 80)
        print(f"{chunk['id']} | {chunk['title']}")
        print("=" * 80)
        print(chunk["text"])
        print()


if __name__ == "__main__":
    chunks = load_markdown_sections("documents/credit_risk_model_doc.md")
    print_chunks(chunks)
