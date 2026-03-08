import ollama
import retriever
import config


ROUTER_PROMPT = """You are a routing assistant. Your only job is to decide if a user message requires searching through documents or not.

Reply with exactly one word:
- RETRIEVE if the question is about RAG, retrieval, embeddings, vector databases, chunking, reranking, language models, or any technical topic that would require document lookup
- DIRECT if the question is casual conversation, greetings, simple math, or something you can answer from general knowledge without any documents

User message: {query}

Reply with RETRIEVE or DIRECT only, nothing else."""


ANSWER_WITH_CONTEXT_PROMPT = """You are a helpful assistant that answers questions about RAG (Retrieval Augmented Generation) and related topics.

Use the following retrieved document chunks to answer the user's question. Base your answer primarily on these chunks. If the chunks do not contain enough information, say so clearly.

Retrieved context:
{context}

Chat history:
{history}

User question: {query}

Answer:"""


ANSWER_DIRECT_PROMPT = """You are a helpful assistant.

Chat history:
{history}

User message: {query}

Answer:"""


def format_history(history: list[dict]) -> str:
    if not history:
        return "No previous conversation."

    lines = []
    for turn in history:
        role = "User" if turn["role"] == "user" else "Assistant"
        lines.append(f"{role}: {turn['content']}")
    return "\n".join(lines)


def format_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks):
        parts.append(
            f"[{i + 1}] Source: {chunk['source_file']} | Page: {chunk['page_number']}\n{chunk['text']}"
        )
    return "\n\n".join(parts)


def route(query: str) -> str:
    prompt = ROUTER_PROMPT.format(query=query)

    response = ollama.chat(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0}
    )

    decision = response["message"]["content"].strip().upper()

    if "RETRIEVE" in decision:
        return "RETRIEVE"
    return "DIRECT"


def answer_with_retrieval(query: str, history: list[dict]) -> tuple[str, list[dict]]:
    chunks = retriever.retrieve(query)

    if not chunks:
        return answer_direct(query, history), []

    context = format_context(chunks)
    history_text = format_history(history)

    prompt = ANSWER_WITH_CONTEXT_PROMPT.format(
        context=context,
        history=history_text,
        query=query
    )

    response = ollama.chat(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": config.TEMPERATURE}
    )

    return response["message"]["content"].strip(), chunks


def answer_direct(query: str, history: list[dict]) -> str:
    history_text = format_history(history)

    prompt = ANSWER_DIRECT_PROMPT.format(
        history=history_text,
        query=query
    )

    response = ollama.chat(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": config.TEMPERATURE}
    )

    return response["message"]["content"].strip()


def run(query: str, history: list[dict]) -> dict:
    decision = route(query)

    if decision == "RETRIEVE":
        answer, chunks = answer_with_retrieval(query, history)
        sources = list(set([c["source_file"] for c in chunks]))
        return {
            "answer": answer,
            "mode": "RETRIEVE",
            "sources": sources
        }
    else:
        answer = answer_direct(query, history)
        return {
            "answer": answer,
            "mode": "DIRECT",
            "sources": []
        }