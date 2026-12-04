"""Semantic search over the pages of one document."""
from dataclasses import dataclass

from . import config, llm


@dataclass
class Hit:
    page: int
    text: str
    image: str          # page image for display (relative to the data folder)
    model_image: str    # cleaned image that the model reads
    score: float        # cosine similarity, higher is closer


def search(collection, question: str, k: int = config.TOP_K) -> list[Hit]:
    count = collection.count()
    if count == 0:
        return []
    result = collection.query(query_embeddings=[llm.embed_query(question)], n_results=min(k, count),
                              include=["documents", "metadatas", "distances"])
    return [Hit(page=int(meta["page"]), text=doc, image=meta["image"], model_image=meta["model_image"],
                score=1.0 - float(dist))
            for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])]


def all_pages(collection) -> list[Hit]:
    result = collection.get(include=["documents", "metadatas"])
    hits = [Hit(page=int(m["page"]), text=d, image=m["image"], model_image=m["model_image"], score=1.0)
            for d, m in zip(result["documents"], result["metadatas"])]
    return sorted(hits, key=lambda h: h.page)
