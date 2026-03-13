# Embeddings Model — Local RAG System

A local Retrieval-Augmented Generation (RAG) system using Ollama + ChromaDB.

## Models

| Role | Model |
|------|-------|
| Embeddings | `qwen3-embedding:0.6b` |
| LLM | `qwen3.5:2b` |

## Prerequisites

1. [Ollama](https://ollama.com) installed and running
2. [uv](https://docs.astral.sh/uv/) package manager installed
3. Pull the required models:
   ```bash
   ollama pull qwen3-embedding:0.6b
   ollama pull qwen3.5:2b
   ```

## Setup

```bash
uv sync
```

## Data Flow

```
files/
  (PDF / TXT)
      │
      ▼
generate_embeddings.py  ──►  chroma_db/
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                           ▼
                 chat.py            embeddings_similarity.py
              (RAG Q&A)               (retrieval debug)
```

## Scripts

### `generate_embeddings.py`
Ingests PDF and TXT files from `files/`, splits them into chunks, embeds each chunk using `qwen3-embedding:0.6b`, and stores the vectors in a local ChromaDB collection.

```bash
uv run python generate_embeddings.py
```

### `chat.py`
Interactive RAG Q&A. Retrieves the most relevant chunks from ChromaDB for a given query, then streams an answer from the LLM with cited sources.

```bash
uv run python chat.py
```

### `embeddings_similarity.py`
Debug/inspection tool. Runs a retrieval query against ChromaDB and prints the matching chunks and similarity scores — without invoking the LLM.

```bash
uv run python embeddings_similarity.py
```

### `check_device.py`
Diagnostic utility. Reports whether Ollama is running inference on GPU or CPU.

```bash
uv run python check_device.py
```

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `chromadb` | >=1.5.5 | Local vector store |
| `ollama` | >=0.6.1 | Embeddings & LLM inference via Ollama |
| `pymupdf` | >=1.27.2 | PDF parsing |
