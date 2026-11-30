
from pathlib import Path
import chromadb

from app.embedding import get_embedding_model

def ingest_documents():
    # Read FAQ knowledge base
    file_path = Path("data/customer_faq.txt")
    text = file_path.read_text(encoding="utf-8")

    # Split text into sections
    chunks = [
        chunk.strip()
        for chunk in text.split("\n\n")
        if chunk.strip()
    ]

    # Create embeddings
    embeddings_model = get_embedding_model()
    vectors = embeddings_model.embed_documents(chunks)

    # Store in ChromaDB
    client = chromadb.PersistentClient(path="./vector_db")

    collection = client.get_or_create_collection(
        name="customer_support",
        metadata={"hnsw:space": "cosine"}
    )

    collection.upsert(
        ids=[f"faq_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=vectors
    )

    print(f"Successfully stored {len(chunks)} FAQ sections in ChromaDB.")

if __name__ == "__main__":
    ingest_documents()
