import re
import hashlib
import json
import os
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from model_docs import MODEL_DOC_CHUNKS


TOP_K = 3
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EMBEDDINGS_CACHE_PATH = DATA_DIR / "chunk_embeddings.npy"
METADATA_CACHE_PATH = DATA_DIR / "chunk_metadata.json"


class MiniRAGAssistant:
    def __init__(
        self,
        chunks: List[Dict[str, str]] = MODEL_DOC_CHUNKS,
        top_k: int = TOP_K,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        use_cache: bool = True,
    ):
        """
        Initialize the mini RAG assistant.

        Loads the embedding model once.
        Builds or loads chunk embeddings.
        """
        load_dotenv()

        self.chunks = chunks
        self.top_k = top_k
        self.embedding_model_name = embedding_model_name
        self.use_cache = use_cache

        DATA_DIR.mkdir(parents=True, exist_ok=True)

        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        self.corpus_texts = self._build_corpus_texts(self.chunks)

        if self.use_cache and self._is_cache_valid():
            print("Loading chunk embeddings from cache...")
            self.chunk_embeddings = np.load(EMBEDDINGS_CACHE_PATH)
        else:
            print("Building chunk embeddings...")
            self.chunk_embeddings = self._embed_texts(self.corpus_texts)

            if self.use_cache:
                print("Saving chunk embeddings to cache...")
                self._save_cache()

        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.llm_model = os.getenv("LLM_MODEL", "gpt-4.1-mini")

        print("MiniRAGAssistant is ready.")

    def _build_corpus_texts(self, chunks: List[Dict[str, str]]) -> List[str]:
        """
        Combine title and text so retrieval can match both section name and content.
        """
        return [
            f"{chunk['title']}\n{chunk['text']}"
            for chunk in chunks
        ]

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Convert text into normalized embedding vectors.
        """
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.array(embeddings)

    def _compute_chunks_hash(self) -> str:
        """
        Compute a stable hash of chunks and embedding model name.

        If chunks or embedding model change, cache should be invalidated.
        """
        payload = {
            "embedding_model_name": self.embedding_model_name,
            "chunks": self.chunks,
        }

        payload_str = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
        )

        return hashlib.sha256(payload_str.encode("utf-8")).hexdigest()

    def _is_cache_valid(self) -> bool:
        """
        Check whether local embedding cache exists and matches current chunks.
        """
        if not EMBEDDINGS_CACHE_PATH.exists():
            return False

        if not METADATA_CACHE_PATH.exists():
            return False

        try:
            with open(METADATA_CACHE_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            expected_hash = self._compute_chunks_hash()
            cached_hash = metadata.get("chunks_hash")

            if cached_hash != expected_hash:
                return False

            cached_num_chunks = metadata.get("num_chunks")
            if cached_num_chunks != len(self.chunks):
                return False

            return True

        except Exception:
            return False

    def _save_cache(self) -> None:
        """
        Save embeddings and metadata to local cache files.
        """
        np.save(EMBEDDINGS_CACHE_PATH, self.chunk_embeddings)

        metadata = {
            "embedding_model_name": self.embedding_model_name,
            "num_chunks": len(self.chunks),
            "chunks_hash": self._compute_chunks_hash(),
        }

        with open(METADATA_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def retrieve(self, question: str) -> List[Dict[str, Any]]:
        """
        Retrieve top_k chunks using cosine similarity.
        """
        question_embedding = self._embed_texts([question])

        scores = cosine_similarity(question_embedding, self.chunk_embeddings)[0]

        top_indices = np.argsort(scores)[::-1][:self.top_k]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            chunk = self.chunks[idx]
            results.append(
                {
                    "rank": rank,
                    "score": float(scores[idx]),
                    "id": chunk["id"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                }
            )

        return results

    def build_rag_prompt(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> str:
        """
        Build the RAG prompt manually.
        """
        context_blocks = []

        for chunk in retrieved_chunks:
            context_blocks.append(
                f"[{chunk['id']}] {chunk['title']}\n{chunk['text']}"
            )

        context = "\n\n".join(context_blocks)

        prompt = f"""
You are a model documentation assistant.

Answer the user's question using ONLY the provided context.

Rules:
1. If the answer is not supported by the context, say: "I don't know based on the provided model document."
2. Include citations using document IDs, for example: [DOC-001].
3. Be concise but complete.
4. Do not invent model details.
5. Do not use outside knowledge.

Context:
{context}

User question:
{question}

Answer:
""".strip()

        return prompt

    def call_llm(self, prompt: str) -> str:
        """
        Call the LLM.
        """
        response = self.client.responses.create(
            model=self.llm_model,
            input=prompt,
        )

        return response.output_text
    
    def parse_citations(self, answer: str) -> List[str]:
        """Extract citations like [DOC-001], [DOC-005] from the final answer."""
   
        citations = re.findall(r"\[(DOC-\d{3})\]", answer)
        return sorted(set(citations))

    def build_structured_response(
        self,
        question: str,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]],
        prompt: str,
    ) -> Dict[str, Any]:
        """
        Build a structured response that separates answer, citations, and sources.
        """
        citations = self.parse_citations(answer)

        cited_sources = []

        for chunk in retrieved_chunks:
            if chunk["id"] in citations:
                cited_sources.append(
                    {
                        "id": chunk["id"],
                        "title": chunk["title"],
                        "score": chunk["score"],
                        "text": chunk["text"],
                    }
                )

        return {
            "question": question,
            "answer": answer,
            "citations": citations,
            "sources": cited_sources,
            "retrieved_chunks": retrieved_chunks,
            "prompt": prompt,
        }

    def answer_question(self, question: str) -> Dict[str, Any]:
        """
        Full RAG pipeline:
        question -> retrieval -> prompt -> LLM answer -> structured response
        """
        retrieved_chunks = self.retrieve(question)
        prompt = self.build_rag_prompt(question, retrieved_chunks)
        answer = self.call_llm(prompt)

        return self.build_structured_response(
            question=question,
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            prompt=prompt,
        )


def print_result(result: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print("QUESTION")
    print("=" * 80)
    print(result["question"])

    print("\n" + "=" * 80)
    print("RETRIEVED CHUNKS")
    print("=" * 80)

    for chunk in result["retrieved_chunks"]:
        print(
            f"Rank {chunk['rank']} | "
            f"{chunk['id']} | "
            f"{chunk['title']} | "
            f"score={chunk['score']:.4f}"
        )
        print(chunk["text"])
        print("-" * 80)

    print("\n" + "=" * 80)
    print("ANSWER")
    print("=" * 80)
    print(result["answer"])

    print("\n" + "=" * 80)
    print("CITATIONS")
    print("=" * 80)
    print(result["citations"])

    print("\n" + "=" * 80)
    print("SOURCES")
    print("=" * 80)

    if not result["sources"]:
        print("No cited sources.")
    else:
        for source in result["sources"]:
            print(
                f"{source['id']} | "
                f"{source['title']} | "
                f"score={source['score']:.4f}"
            )


if __name__ == "__main__":
    assistant = MiniRAGAssistant()

    question = "When should the model risk management team be escalated?"
    result = assistant.answer_question(question)

    print_result(result)