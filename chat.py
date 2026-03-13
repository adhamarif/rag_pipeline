import sys

import chromadb
import ollama

EMBED_MODEL = "qwen3-embedding:0.6b"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "documents"
TOP_K = 1
LLM_MODEL = "qwen3.5:2b"
SIMILARITY_THRESHOLD = 0.65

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


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=OllamaEmbedder(),
        metadata={"hnsw:space": "cosine"},
    )


def main():
    if len(sys.argv) < 2:
        print("Usage: python chat.py <prompt>", file=sys.stderr)
        sys.exit(1)

    prompt = " ".join(sys.argv[1:])

    # 1. Retrieval
    collection = get_collection()
    results = collection.query(query_texts=[prompt], n_results=TOP_K)

    filtered_docs = [
        (text, metadata)
        for text, metadata, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
        if distance <= SIMILARITY_THRESHOLD
    ]

    if not filtered_docs:
        print("Tiada maklumat yang relevan ditemui.")
        return

    # 2. Build context
    context_parts = []
    sources = set()
    for text, metadata in filtered_docs:
        source = metadata["source"]
        context_parts.append(f"[Sumber: {source}]\n{text}")
        sources.add(source)

    context = "\n\n---\n\n".join(context_parts)

    # 3. Format messages
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Konteks:\n{context}\n\nSoalan: {prompt}"},
    ]

    # 4. Stream LLM response
    stream = ollama.chat(model=LLM_MODEL, messages=messages, stream=True)

    for chunk in stream:
        token = chunk["message"]["content"]
        if token:
            print(token, end="", flush=True)

    # 6. Print sources
    print(f"\n\nSumber: {', '.join(sorted(sources))}")


if __name__ == "__main__":
    main()
