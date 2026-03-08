import os
from dotenv import load_dotenv

load_dotenv()

# Qdrant
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_documents")

# Ollama
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")

# Generation
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.7))

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 64))

# Retrieval
RERANK_INITIAL_K = int(os.getenv("RERANK_INITIAL_K", 20))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", 5))

# Cohere
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

# Chat history
HISTORY_FILE = os.getenv("HISTORY_FILE", "chat_history.json")
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", 10))

# Documents
DOCUMENTS_DIR = "documents"

# Embedding dimension for nomic-embed-text
EMBEDDING_DIM = 768