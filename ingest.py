import os
import sys
import fitz
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import ollama
import uuid

import config

def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    pages = []
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text().strip()
        if text:
            pages.append({
                "text": text,
                "page_number": page_num + 1
            })
    doc.close()
    return pages


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - chunk_overlap

    return chunks


def get_embedding(text: str) -> list[float]:
    response = ollama.embeddings(
        model=config.EMBEDDING_MODEL,
        prompt=text
    )
    return response["embedding"]


def reset_collection(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if config.COLLECTION_NAME in existing:
        print(f"Deleting existing collection: {config.COLLECTION_NAME}")
        client.delete_collection(config.COLLECTION_NAME)

    client.create_collection(
        collection_name=config.COLLECTION_NAME,
        vectors_config=VectorParams(
            size=config.EMBEDDING_DIM,
            distance=Distance.COSINE
        )
    )
    print(f"Created fresh collection: {config.COLLECTION_NAME}")


def ingest_documents():
    if not os.path.exists(config.DOCUMENTS_DIR):
        print(f"Documents directory not found: {config.DOCUMENTS_DIR}")
        sys.exit(1)

    pdf_files = sorted([
        f for f in os.listdir(config.DOCUMENTS_DIR)
        if f.lower().endswith(".pdf")
    ])

    if not pdf_files:
        print("No PDF files found in documents/")
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF files")

    client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
    reset_collection(client)

    total_chunks = 0

    for pdf_file in pdf_files:
        pdf_path = os.path.join(config.DOCUMENTS_DIR, pdf_file)
        print(f"\nProcessing: {pdf_file}")

        pages = extract_text_from_pdf(pdf_path)
        if not pages:
            print(f"  No text extracted, skipping.")
            continue

        points = []
        chunk_index = 0

        for page in pages:
            page_chunks = chunk_text(page["text"], config.CHUNK_SIZE, config.CHUNK_OVERLAP)

            for chunk in page_chunks:
                embedding = get_embedding(chunk)

                point = PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload={
                        "text": chunk,
                        "source_file": pdf_file,
                        "chunk_index": chunk_index,
                        "page_number": page["page_number"]
                    }
                )
                points.append(point)
                chunk_index += 1

        print(f"  Pages: {len(pages)} | Chunks: {chunk_index}")

        client.upsert(
            collection_name=config.COLLECTION_NAME,
            points=points
        )

        total_chunks += chunk_index
        print(f"  Stored {chunk_index} chunks from {pdf_file}")

    print(f"\nIngestion complete. Total chunks stored: {total_chunks}")


if __name__ == "__main__":
    ingest_documents()