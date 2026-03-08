import cohere
import ollama
from qdrant_client import QdrantClient

import config


def get_embedding(text: str) -> list[float]:
    response = ollama.embeddings(
        model=config.EMBEDDING_MODEL,
        prompt=text
    )
    return response["embedding"]


def search_qdrant(query_embedding: list[float], top_k: int) -> list[dict]:
    client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)

    results = client.search(
        collection_name=config.COLLECTION_NAME,
        query_vector=query_embedding,
        limit=top_k,
        with_payload=True
    )

    return [
        {
            "text": r.payload["text"],
            "source_file": r.payload["source_file"],
            "chunk_index": r.payload["chunk_index"],
            "page_number": r.payload.get("page_number", -1),
            "score": r.score
        }
        for r in results
    ]


def rerank(query: str, candidates: list[dict]) -> list[dict]:
    co = cohere.Client(api_key=config.COHERE_API_KEY)

    documents = [c["text"] for c in candidates]

    response = co.rerank(
        model="rerank-english-v3.0",
        query=query,
        documents=documents,
        top_n=config.RERANK_TOP_K
    )

    reranked = []
    for r in response.results:
        candidate = candidates[r.index].copy()
        candidate["rerank_score"] = r.relevance_score
        reranked.append(candidate)

    return reranked


def retrieve(query: str) -> list[dict]:
    query_embedding = get_embedding(query)
    candidates = search_qdrant(query_embedding, top_k=config.RERANK_INITIAL_K)

    if not candidates:
        return []

    reranked = rerank(query, candidates)
    return reranked


if __name__ == "__main__":
    test_query = "What is RAG and how does it work?"
    print(f"Query: {test_query}\n")

    results = retrieve(test_query)

    for i, r in enumerate(results):
        print(f"--- Result {i + 1} ---")
        print(f"Source: {r['source_file']} | Page: {r['page_number']} | Rerank score: {r['rerank_score']:.4f}")
        print(f"Text: {r['text'][:300]}")
        print()