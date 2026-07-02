import argparse
import json
from typing import Optional, List, Dict

from document_loader import load_markdown_sections
from model_docs import MODEL_DOC_CHUNKS
from rag import MiniRAGAssistant, print_result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ask one question to the Mini RAG Assistant."
    )

    parser.add_argument(
        "question",
        type=str,
        help="Question to ask about the model document.",
    )

    parser.add_argument(
        "--doc",
        type=str,
        default=None,
        help=(
            "Optional path to a markdown model document. "
            "If provided, chunks are loaded from the markdown document. "
            "If omitted, built-in manual chunks are used."
        ),
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show retrieved chunks and similarity scores.",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON response.",
    )

    return parser.parse_args()


def load_chunks(doc_path: Optional[str]) -> List[Dict[str, str]]:
    """
    Load chunks either from a markdown document or from built-in manual chunks.
    """
    if doc_path:
        print(f"Loading chunks from markdown document: {doc_path}")
        return load_markdown_sections(doc_path)

    print("Loading built-in manual chunks.")
    return MODEL_DOC_CHUNKS


def build_json_output(result):
    return {
        "question": result["question"],
        "answer": result["answer"],
        "citations": result["citations"],
        "sources": [
            {
                "id": source["id"],
                "title": source["title"],
                "score": round(source["score"], 4),
            }
            for source in result["sources"]
        ],
    }


def print_answer_only(result):
    print("\nAnswer:")
    print(result["answer"])

    if result["citations"]:
        print("\nCitations:")
        print(", ".join(result["citations"]))

    if result["sources"]:
        print("\nSources:")
        for source in result["sources"]:
            print(f"- {source['id']}: {source['title']}")

    print()


def main():
    args = parse_args()

    if args.debug and args.json:
        raise ValueError("Please use either --debug or --json, not both.")

    chunks = load_chunks(args.doc)
    assistant = MiniRAGAssistant(chunks=chunks)

    result = assistant.answer_question(args.question)

    if args.debug:
        print_result(result)
    elif args.json:
        print(json.dumps(build_json_output(result), indent=2))
    else:
        print_answer_only(result)


if __name__ == "__main__":
    main()