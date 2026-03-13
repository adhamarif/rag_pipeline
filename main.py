import argparse
import re
import time
from pathlib import Path

import chromadb
import fitz
import ollama

FILES_DIR = Path("files")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "documents"
EMBED_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "qwen3.5:2b"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3

SYSTEM_PROMPT = """Anda adalah pembantu AI yang menjawab soalan berdasarkan konteks yang diberikan.
Jawab dalam bahasa yang sama dengan soalan pengguna.
Jika jawapan tidak terdapat dalam konteks, nyatakan bahawa anda tidak mempunyai maklumat tersebut.
Jangan mencipta maklumat yang tiada dalam konteks."""


class OllamaEmbedder(chromadb.EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        response = ollama.embed(model=EMBED_MODEL, input=input)
        return response["embeddings"]


def load_documents(directory: Path) -> list[dict]:
    docs = []
    for path in sorted(directory.iterdir()):
        if path.suffix == ".txt":
            text = path.read_text(encoding="utf-8")
            docs.append({"source": path.name, "text": text})
        elif path.suffix == ".pdf":
            doc = fitz.open(path)
            text = "\n\n".join(page.get_text() for page in doc)
            doc.close()
            docs.append({"source": path.name, "text": text})
    return docs


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) + 1 <= chunk_size:
            current_chunk = f"{current_chunk}\n{para}".strip() if current_chunk else para
        else:
            if current_chunk:
                chunks.append(current_chunk)
            if len(para) > chunk_size:
                words = para.split()
                current_chunk = ""
                for word in words:
                    if len(current_chunk) + len(word) + 1 <= chunk_size:
                        current_chunk = f"{current_chunk} {word}".strip() if current_chunk else word
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        current_chunk = word
            else:
                current_chunk = para

    if current_chunk:
        chunks.append(current_chunk)

    if not chunks and text.strip():
        chunks.append(text.strip())

    return chunks


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=OllamaEmbedder(),
        metadata={"hnsw:space": "cosine"},
    )


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def ingest():
    print(f"Loading documents from {FILES_DIR}/...")
    docs = load_documents(FILES_DIR)
    if not docs:
        print("No documents found.")
        return

    collection = get_collection()
    total_chunks = 0

    for doc in docs:
        chunks = chunk_text(doc["text"])
        ids = [f"{doc['source']}::chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source": doc["source"], "chunk_index": i} for i in range(len(chunks))]

        collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        total_chunks += len(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"\nIngested {total_chunks} chunks from {len(docs)} files.")


def query(question: str) -> str:
    collection = get_collection()
    results = collection.query(query_texts=[question], n_results=TOP_K)

    if not results["documents"][0]:
        return "Tiada dokumen ditemui. Sila jalankan 'ingest' terlebih dahulu."

    context_parts = []
    for text, metadata in zip(results["documents"][0], results["metadatas"][0]):
        context_parts.append(f"[Sumber: {metadata['source']}]\n{text}")

    context = "\n\n---\n\n".join(context_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Konteks:\n{context}\n\nSoalan: {question}"},
    ]

    response = ollama.chat(model=LLM_MODEL, messages=messages)
    return strip_thinking(response["message"]["content"])


def chat():
    print("RAG Chat (taip 'exit' untuk keluar)")
    print("-" * 40)

    while True:
        try:
            question = input("\nSoalan > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSelamat tinggal!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "keluar"):
            print("Selamat tinggal!")
            break

        print("\nMencari jawapan...")
        answer = query(question)
        print(f"\n{answer}")


def benchmark(question: str = "Siapa yang tidur di office?"):
    print(f"Benchmarking RAG pipeline...")
    print(f"Question: {question}\n")

    timings = []

    # 1. ChromaDB init
    t0 = time.perf_counter()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=OllamaEmbedder(),
        metadata={"hnsw:space": "cosine"},
    )
    t1 = time.perf_counter()
    timings.append(("ChromaDB init", t1 - t0))

    # 2. Query embedding
    t0 = time.perf_counter()
    response = ollama.embed(model=EMBED_MODEL, input=[question])
    embedding = response["embeddings"][0]
    t1 = time.perf_counter()
    timings.append(("Query embedding", t1 - t0))

    # 3. Vector search
    t0 = time.perf_counter()
    results = collection.query(query_embeddings=[embedding], n_results=TOP_K)
    t1 = time.perf_counter()
    timings.append(("Vector search", t1 - t0))

    # 4. LLM response
    context_parts = []
    for text, metadata in zip(results["documents"][0], results["metadatas"][0]):
        context_parts.append(f"[Sumber: {metadata['source']}]\n{text}")
    context = "\n\n---\n\n".join(context_parts)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Konteks:\n{context}\n\nSoalan: {question}"},
    ]

    t0 = time.perf_counter()
    llm_response = ollama.chat(model=LLM_MODEL, messages=messages)
    t1 = time.perf_counter()
    timings.append(("LLM response", t1 - t0))

    # Print results
    total = sum(t for _, t in timings)
    for i, (label, duration) in enumerate(timings, 1):
        dots = "." * (30 - len(label))
        print(f"[{i}/4] {label} {dots} {duration:.2f}s")
    print("-" * 45)
    dots = "." * (30 - len("Total"))
    print(f"      Total {dots} {total:.2f}s")

    answer = strip_thinking(llm_response["message"]["content"])
    print(f"\nAnswer: {answer}")


def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline with Ollama")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("ingest", help="Ingest documents from files/ folder")
    subparsers.add_parser("chat", help="Start interactive chat")

    query_parser = subparsers.add_parser("query", help="One-shot query")
    query_parser.add_argument("question", help="Question to ask")

    bench_parser = subparsers.add_parser("benchmark", help="Benchmark pipeline timing")
    bench_parser.add_argument("question", nargs="?", default="Siapa yang tidur di office?", help="Question to benchmark")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest()
    elif args.command == "chat":
        chat()
    elif args.command == "query":
        print("Mencari jawapan...")
        answer = query(args.question)
        print(f"\n{answer}")
    elif args.command == "benchmark":
        benchmark(args.question)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
