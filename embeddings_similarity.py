import sys

import chromadb
import ollama

EMBED_MODEL = "qwen3-embedding:0.6b"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "documents"
TOP_K = 1
SIMILARITY_THRESHOLD = 0.65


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
    collection = get_collection()
    results = collection.query(query_texts=[prompt], n_results=TOP_K)

    filtered = [
        (results["documents"][0][i], results["metadatas"][0][i], results["distances"][0][i])
        for i in range(len(results["documents"][0]))
        if results["distances"][0][i] <= SIMILARITY_THRESHOLD
    ]

    if not filtered:
        print("No results above similarity threshold.")
        return

    for i, (chunk, metadata, distance) in enumerate(filtered):
        source = metadata.get("source", "unknown")
        print(f"--- Result {i + 1} (source: {source}, distance: {distance:.4f}) ---")
        print(chunk)
        print()


if __name__ == "__main__":
    main()
