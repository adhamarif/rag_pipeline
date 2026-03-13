from pathlib import Path
import fitz
import chromadb
from chromadb import Collection, Documents, EmbeddingFunction, Embeddings
from ollama import Client

# from chunker import chunk_text
# from document_loader import load_documents
# from embedder import get_collection, store_embeddings

FILES_DIR = Path("files")
DB_PATH = "chroma_db"
COLLECTION_NAME = "documents"

def load_documents(directory: Path) -> list[dict]:
    """Load .txt and .pdf files from a directory."""
    documents = []
    for path in sorted(directory.iterdir()):
        if path.suffix == ".txt":
            text = path.read_text(encoding="utf-8")
            documents.append({"source": path.name, "text": text})
        elif path.suffix == ".pdf":
            doc = fitz.open(path)
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
            documents.append({"source": path.name, "text": text})
    return documents

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into chunks with overlap, respecting paragraph boundaries."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            # Flush current chunk first
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""
            # Word-boundary split for large paragraphs
            words = para.split()
            piece = ""
            for word in words:
                candidate = f"{piece} {word}".strip()
                if len(candidate) > chunk_size and piece:
                    chunks.append(piece)
                    # Overlap: keep tail of previous piece
                    overlap_words = piece.split()[-overlap // 5 :] if overlap else []
                    piece = " ".join(overlap_words + [word])
                else:
                    piece = candidate
            if piece:
                current_chunk = piece
        elif len(current_chunk) + len(para) + 2 > chunk_size:
            if current_chunk:
                chunks.append(current_chunk)
            # Overlap: keep tail of previous chunk
            if overlap and current_chunk:
                tail = current_chunk[-overlap:]
                current_chunk = tail + "\n\n" + para
            else:
                current_chunk = para
        else:
            current_chunk = f"{current_chunk}\n\n{para}".strip()

    if current_chunk:
        chunks.append(current_chunk)
    return chunks

class OllamaEmbedder(EmbeddingFunction):
    def __init__(self, model: str = "qwen3-embedding:0.6b"):
        self.client = Client()
        self.model = model

    def __call__(self, input: Documents) -> Embeddings:
        results = self.client.embed(model=self.model, input=input)
        return results["embeddings"]


def get_collection(db_path: str, collection_name: str) -> Collection:
    """Get or create a persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=db_path)
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=OllamaEmbedder(),
        metadata={"hnsw:space": "cosine"},
    )

def store_embeddings(collection: Collection, source: str, chunks: list[str]) -> None:
    """Upsert chunks with metadata into the collection."""
    ids = [f"{source}::chunk{i}" for i in range(len(chunks))]
    metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
    collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)


def main():
    documents = load_documents(FILES_DIR)
    if not documents:
        print("No documents found in", FILES_DIR)
        return

    collection = get_collection(DB_PATH, COLLECTION_NAME)
    total_chunks = 0

    for doc in documents:
        chunks = chunk_text(doc["text"])
        store_embeddings(collection, doc["source"], chunks)
        total_chunks += len(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"\nDone — {len(documents)} files, {total_chunks} chunks stored.")


if __name__ == "__main__":
    main()
