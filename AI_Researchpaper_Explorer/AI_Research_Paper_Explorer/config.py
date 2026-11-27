
"""Configuration for AI Research Paper Explorer."""

import os
from dotenv import load_dotenv

load_dotenv()

# Groq API
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEN_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "")

# Local embedding model (does not use Groq API)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# PDF chunking
CHUNK_SIZE = 900
CHUNK_OVERLAP = 100

# Retrieval
TOP_K = 2

# Embedding batch size
EMBED_BATCH = 50

# Maximum text characters sent to the LLM per analysis context
MAX_CONTEXT_CHARS = 6000
