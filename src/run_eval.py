import argparse
import re
from typing import Optional, List, Dict

from document_loader import load_markdown_sections
from model_docs import MODEL_DOC_CHUNKS
from rag import MiniRAGAssistant
from eval_questions import EVAL_QUESTIONS, UNKNOWN_QUESTIONS


UNKNOWN_RESPONSE = "I don't know based on the provided model document."


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run RAG evaluation on manual chunks or a markdown document."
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


def hit_at_k(retrieved_chunks, expected_citations, k):
    retrieved_ids = [chunk["id"] for chunk in retrieved_chunks[:k]]
    return any(doc_id in retrieved_ids for doc_id in expected_citations)


def parse_citations(answer):
    citations = re.findall(r"\[(DOC-\d{3})\]", answer)
    return sorted(set(citations))


def answer_citation_hit(answer, expected_citations):
    answer_citations = parse_citations(answer)
    return any(doc_id in answer_citations for doc_id in expected_citations)


def is_unknown_answer(answer):
    normalized_answer = answer.strip().lower()
    normalized_unknown = UNKNOWN_RESPONSE.lower()
    return normalized_unknown in normalized_answer


def run_known_eval(assistant):
    total = len(EVAL_QUESTIONS)

    hit_1_count = 0
    hit_3_count = 0
    answer_citation_hit_count = 0

    print("\n" + "#" * 80)
    print("KNOWN QUESTION EVAL")
    print("#" * 80)

    for item in EVAL_QUESTIONS:
        print("\n" + "=" * 80)
        print(f"{item['id']}: {item['question']}")
        print("=" * 80)

        result = assistant.answer_question(item["question"])

        retrieved_ids = [chunk["id"] for chunk in result["retrieved_chunks"]]

        hit_1 = hit_at_k(
            result["retrieved_chunks"],
            item["expected_citations"],
            k=1,
        )

        hit_3 = hit_at_k(
            result["retrieved_chunks"],
            item["expected_citations"],
            k=3,
        )

        final_answer_citations = parse_citations(result["answer"])
        citation_hit = answer_citation_hit(
            result["answer"],
            item["expected_citations"],
        )

        if hit_1:
            hit_1_count += 1

        if hit_3:
            hit_3_count += 1

        if citation_hit:
            answer_citation_hit_count += 1

        print(f"Expected citations:     {item['expected_citations']}")
        print(f"Retrieved top-3:         {retrieved_ids}")
        print(f"Final answer citations: {final_answer_citations}")
        print(f"Hit@1:                   {hit_1}")
        print(f"Hit@3:                   {hit_3}")
        print(f"Answer citation hit:     {citation_hit}")
        print("\nAnswer:")
        print(result["answer"])

    return {
        "known_total": total,
        "hit_1_count": hit_1_count,
        "hit_3_count": hit_3_count,
        "answer_citation_hit_count": answer_citation_hit_count,
    }


def run_unknown_eval(assistant):
    total = len(UNKNOWN_QUESTIONS)
    unknown_refusal_count = 0

    print("\n" + "#" * 80)
    print("UNKNOWN QUESTION EVAL")
    print("#" * 80)

    for item in UNKNOWN_QUESTIONS:
        print("\n" + "=" * 80)
        print(f"{item['id']}: {item['question']}")
        print("=" * 80)

        result = assistant.answer_question(item["question"])

        retrieved_ids = [chunk["id"] for chunk in result["retrieved_chunks"]]
        final_answer_citations = parse_citations(result["answer"])
        unknown_refusal = is_unknown_answer(result["answer"])

        if unknown_refusal:
            unknown_refusal_count += 1

        print(f"Retrieved top-3:         {retrieved_ids}")
        print(f"Final answer citations: {final_answer_citations}")
        print(f"Unknown refusal:         {unknown_refusal}")
        print("\nAnswer:")
        print(result["answer"])

    return {
        "unknown_total": total,
        "unknown_refusal_count": unknown_refusal_count,
    }


def main():
    args = parse_args()

    chunks = load_chunks(args.doc)
    assistant = MiniRAGAssistant(chunks=chunks)

    known_metrics = run_known_eval(assistant)
    unknown_metrics = run_unknown_eval(assistant)

    known_total = known_metrics["known_total"]
    unknown_total = unknown_metrics["unknown_total"]

    print("\n" + "=" * 80)

    if args.doc:
        print("OVERALL EVAL SUMMARY - MARKDOWN DOCUMENT")
    else:
        print("OVERALL EVAL SUMMARY - BUILT-IN MANUAL CHUNKS")

    print("=" * 80)

    print(
        f"Hit@1:                "
        f"{known_metrics['hit_1_count']}/{known_total} = "
        f"{known_metrics['hit_1_count'] / known_total:.2%}"
    )

    print(
        f"Hit@3:                "
        f"{known_metrics['hit_3_count']}/{known_total} = "
        f"{known_metrics['hit_3_count'] / known_total:.2%}"
    )

    print(
        f"Answer citation hit:  "
        f"{known_metrics['answer_citation_hit_count']}/{known_total} = "
        f"{known_metrics['answer_citation_hit_count'] / known_total:.2%}"
    )

    print(
        f"Unknown refusal rate: "
        f"{unknown_metrics['unknown_refusal_count']}/{unknown_total} = "
        f"{unknown_metrics['unknown_refusal_count'] / unknown_total:.2%}"
    )


if __name__ == "__main__":
    main()