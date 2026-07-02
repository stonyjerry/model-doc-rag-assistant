# Model Document RAG Assistant

A lightweight Retrieval-Augmented Generation (RAG) assistant for answering questions about model documentation.

This project is intentionally built without LangChain or other high-level RAG frameworks. The goal is to understand and implement the core RAG pipeline manually using Python.

## Project Goal

The assistant answers questions about a mock credit risk model document using:

- Manually written model document chunks
- Sentence-transformer embeddings
- Cosine similarity retrieval
- Top-k retrieval
- RAG prompt construction
- LLM-based answer generation
- Citations
- Retrieval and answer evaluation
- Unknown-question refusal testing
- Embedding cache
- Interactive CLI
- JSON output mode

## RAG Pipeline

```text
User question
    ↓
Embed question
    ↓
Retrieve top-k document chunks using cosine similarity
    ↓
Construct RAG prompt with retrieved context
    ↓
Call LLM
    ↓
Generate answer with citations
    ↓
Return structured response
