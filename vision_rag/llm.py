"""Thin wrapper around the Ollama client: chat (blocking or streamed) and embeddings."""
from collections.abc import Iterator

import ollama

from . import config


def _options(temperature: float) -> dict:
    return dict(config.OLLAMA_OPTIONS, temperature=temperature)


def complete(messages: list[dict], temperature: float = 0.0) -> str:
    """Returns the full reply of the vision model."""
    response = ollama.chat(model=config.VISION_MODEL, messages=messages, options=_options(temperature))
    return response["message"]["content"]


def stream(messages: list[dict], temperature: float = 0.0) -> Iterator[str]:
    """Yields the reply of the vision model piece by piece."""
    for chunk in ollama.chat(model=config.VISION_MODEL, messages=messages, stream=True,
                             options=_options(temperature)):
        yield chunk["message"]["content"]


def _embed(texts: list[str]) -> list[list[float]]:
    texts = [t[:config.MAX_EMBED_CHARS] for t in texts]
    return ollama.embed(model=config.EMBEDDING_MODEL, input=texts, options=config.OLLAMA_OPTIONS)["embeddings"]


# nomic-embed-text is trained with task prefixes; using them improves retrieval.
def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embed(["search_document: " + t for t in texts])


def embed_query(text: str) -> list[float]:
    return _embed(["search_query: " + text])[0]
