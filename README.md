# Model Document RAG Assistant

A from-scratch mini RAG assistant for model documentation, including markdown document ingestion, retrieval, citation, unknown-question refusal, eval metrics, embedding caching, CLI, and JSON output.

This project is intentionally built without LangChain or other high-level RAG frameworks. The goal is to make each core RAG step explicit and easy to understand.

## Project Goal

This project implements a lightweight Retrieval-Augmented Generation (RAG) assistant for answering questions about model documentation.

V0 started with manually written document chunks. V1 adds markdown document ingestion, allowing the assistant to load a model document from a `.md` file, split it into section-based chunks, embed the chunks, retrieve relevant context, and answer questions with citations.

The assistant supports:

- Built-in manual chunks for simple testing
- Markdown document ingestion with section-based chunking
- Sentence-transformer embeddings
- Cosine similarity retrieval
- Top-k retrieval
- RAG prompt construction
- LLM-based answer generation
- Citation parsing and source attribution
- Known-question and unknown-question evaluation
- Embedding cache
- Interactive CLI
- Single-question CLI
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
Parse citations and cited sources
    ↓
Return structured response
```

## Project Structure

```text
model-doc-rag-assistant/
│
├── documents/
│   └── credit_risk_model_doc.md     # Markdown model document used for V1 ingestion
│
├── src/
│   ├── model_docs.py                # V0 built-in manual chunks
│   ├── document_loader.py           # Markdown document loader and section splitter
│   ├── rag.py                       # Core RAG pipeline
│   ├── eval_questions.py            # Known and unknown eval questions
│   ├── run_eval.py                  # Evaluation script with optional --doc support
│   ├── chat.py                      # Interactive CLI with optional --doc support
│   └── ask.py                       # Single-question CLI with optional --doc support
│
├── data/
│   ├── chunk_embeddings.npy         # Cached chunk embeddings
│   └── chunk_metadata.json          # Cache metadata and hash
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -U pip
pip install -r requirements.txt
```

Create environment variables:

```bash
cp .env.example .env
```

Edit `.env`:

```bash
OPENAI_API_KEY=your_api_key_here
LLM_MODEL=gpt-4.1-mini
```

## Using Built-in Manual Chunks

Run a single question using the built-in chunks from `src/model_docs.py`:

```bash
python3 src/ask.py "When does PSI require escalation?"
```

Run eval using built-in chunks:

```bash
python3 src/run_eval.py
```

Start interactive chat using built-in chunks:

```bash
python3 src/chat.py
```

## Using Markdown Document Ingestion

Run a single question using the markdown document:

```bash
python3 src/ask.py "When does PSI require escalation?" --doc documents/credit_risk_model_doc.md
```

Run eval using the markdown document:

```bash
python3 src/run_eval.py --doc documents/credit_risk_model_doc.md
```

Start interactive chat using the markdown document:

```bash
python3 src/chat.py --doc documents/credit_risk_model_doc.md
```

Use JSON output:

```bash
python3 src/ask.py "What algorithm does the production model use?" --doc documents/credit_risk_model_doc.md --json
```

Use debug mode:

```bash
python3 src/ask.py "What are the most important model drivers?" --doc documents/credit_risk_model_doc.md --debug
```

## Example Questions

```text
What is the model used for?

How is default defined?

What algorithm does the production model use?

What are the most important model drivers?

When does PSI require escalation?

When should the model be retrained earlier than the annual review?

Who is the model owner?
```

The last question is intentionally unsupported by the document. The assistant should respond:

```text
I don't know based on the provided model document.
```

## Example Normal Output

```text
Answer:
PSI requires escalation to the model risk management team when it exceeds 0.25 [DOC-011].

Citations:
DOC-011

Sources:
- DOC-011: PSI Thresholds and Model Risk Escalation
```

## Example JSON Output

```json
{
  "question": "What algorithm does the production model use?",
  "answer": "The production model uses gradient boosted decision trees [DOC-005].",
  "citations": [
    "DOC-005"
  ],
  "sources": [
    {
      "id": "DOC-005",
      "title": "Model Algorithm",
      "score": 0.5321
    }
  ]
}
```

## Evaluation

The project includes both known-question and unknown-question evaluation.

Run eval with built-in manual chunks:

```bash
python3 src/run_eval.py
```

Run eval with markdown document ingestion:

```bash
python3 src/run_eval.py --doc documents/credit_risk_model_doc.md
```

The eval currently measures:

- Hit@1
- Hit@3
- Answer citation hit
- Unknown refusal rate

Example result:

```text
Hit@1:                10/10 = 100.00%
Hit@3:                10/10 = 100.00%
Answer citation hit:  10/10 = 100.00%
Unknown refusal rate: 5/5 = 100.00%
```

## Metrics Explained

### Hit@1

Checks whether the expected document chunk is ranked first by retrieval.

```text
Expected citation: DOC-011
Retrieved top-1: DOC-011
Hit@1: True
```

### Hit@3

Checks whether the expected document chunk appears anywhere in the top 3 retrieved chunks.

```text
Expected citation: DOC-011
Retrieved top-3: DOC-011, DOC-002, DOC-008
Hit@3: True
```

### Answer Citation Hit

Checks whether the final LLM answer cites the expected document ID.

```text
Answer:
PSI requires escalation when it exceeds 0.25 [DOC-011].

Answer citation hit: True
```

### Unknown Refusal Rate

Checks whether the assistant refuses to answer when the retrieved document does not support the question.

Expected refusal:

```text
I don't know based on the provided model document.
```

## Core Components

### Document Chunks

V0 uses manually written chunks in `src/model_docs.py`.

Each chunk has:

```python
{
    "id": "DOC-001",
    "title": "Model Purpose, Overview, and Intended Use",
    "text": "..."
}
```

V1 loads chunks from a markdown file:

```text
documents/credit_risk_model_doc.md
```

The document loader splits sections based on level-2 markdown headings:

```markdown
## Model Algorithm

The production model is based on gradient boosted decision trees.
```

This becomes:

```python
{
    "id": "DOC-005",
    "title": "Model Algorithm",
    "text": "The production model is based on gradient boosted decision trees."
}
```

### Embeddings

The project uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Each document chunk is embedded into a vector. Query embeddings are compared with chunk embeddings during retrieval.

### Retrieval

Retrieval uses cosine similarity:

```text
question embedding vs. chunk embeddings
```

The assistant retrieves the top 3 chunks by default.

### Prompting

The RAG prompt instructs the LLM to:

- Answer only using the provided context
- Include document ID citations
- Refuse unsupported questions
- Avoid outside knowledge
- Avoid inventing model details

### Structured Response

The assistant returns a structured result with:

```python
{
    "question": "...",
    "answer": "...",
    "citations": ["DOC-011"],
    "sources": [
        {
            "id": "DOC-011",
            "title": "PSI Thresholds and Model Risk Escalation",
            "score": 0.4484,
            "text": "..."
        }
    ],
    "retrieved_chunks": [...],
    "prompt": "..."
}
```

## Embedding Cache

Chunk embeddings are cached in:

```text
data/chunk_embeddings.npy
data/chunk_metadata.json
```

The cache is automatically invalidated when:

- The document chunks change
- The embedding model name changes
- The number of chunks changes

This avoids recomputing chunk embeddings every time the assistant starts.

## Current Features

- From-scratch RAG pipeline without LangChain
- Manual chunk mode for quick testing
- Markdown document ingestion
- Section-based chunking from `##` headings
- Sentence-transformer embeddings
- Cosine similarity retrieval
- Top-k retrieval with configurable `top_k`
- Prompt-based grounded answer generation
- Citation parsing
- Structured response with answer, citations, and sources
- Embedding cache with automatic invalidation
- Known-question eval
- Unknown-question refusal eval
- Hit@1, Hit@3, answer citation hit, and unknown refusal rate
- Interactive CLI
- Single-question CLI
- JSON output mode
- Debug mode for inspecting retrieved chunks and similarity scores

## Why No LangChain?

This project intentionally avoids LangChain and other high-level RAG frameworks so that each core RAG step is explicit:

```text
document loading
chunking
embedding
retrieval
prompt construction
generation
citation parsing
evaluation
caching
```

Frameworks can be introduced later after the core mechanics are clear.

## Current Limitations

- Uses section-based markdown chunking only
- Does not yet support multiple documents
- Does not yet support PDF ingestion
- Uses in-memory retrieval instead of a vector database
- Uses a small eval set
- Does not yet support reranking
- Does not yet support hybrid keyword + vector search
- Does not yet have a web UI or API endpoint
- Does not yet perform automated answer faithfulness grading beyond citation checks and unknown refusal tests

## Next Steps

Potential future versions:

- Add support for multiple markdown documents
- Add automatic chunking for long sections
- Add PDF ingestion
- Add hybrid keyword + vector retrieval
- Add reranking
- Add larger eval sets
- Add answer faithfulness checks
- Add FastAPI endpoint
- Add Streamlit UI
- Add vector database support