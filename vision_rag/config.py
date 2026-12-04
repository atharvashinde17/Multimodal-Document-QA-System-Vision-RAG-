"""All settings in one place. Each can be overridden with an environment variable."""
import os
from pathlib import Path

# Models served by Ollama (https://ollama.com)
VISION_MODEL = os.environ.get("VRAG_VISION_MODEL", "qwen2.5vl:3b")
EMBEDDING_MODEL = os.environ.get("VRAG_EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_OPTIONS = {"num_gpu": 99}          # offload all layers to the GPU when one is available

# Where the library (SQLite), the vectors (ChromaDB) and the page images are stored
DATA_DIR = Path(os.environ.get("VRAG_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))

# Ingestion
PAGE_DPI = int(os.environ.get("VRAG_PAGE_DPI", "150"))            # resolution used to render PDF pages
MAX_IMAGE_SIDE = int(os.environ.get("VRAG_MAX_IMAGE_SIDE", "1280"))  # longest side of images sent to the model
ENHANCE_IMAGES = os.environ.get("VRAG_ENHANCE", "1") != "0"         # OpenCV shadow removal + contrast boost
MAX_EMBED_CHARS = 6000                                              # text per page passed to the embedder

# Question answering
TOP_K = 3                  # pages retrieved per question
CONTEXT_PAGES = 2          # best pages whose images and text are given to the model
WEAK_MATCH_SCORE = 0.50    # below this similarity, the relevance guard checks a factual question first
HISTORY_TURNS = 4          # previous question/answer pairs kept in the conversation
SUMMARY_CHUNK_CHARS = 12000  # longer documents are summarised chunk by chunk, then combined

# Calculator sandbox
SANDBOX_TIMEOUT_S = 10
MAX_FIX_ATTEMPTS = 3

NOT_FOUND = "The answer isn't available in the document."
