"""The document library: a SQLite catalogue, one ChromaDB collection per document, and the page images.

Each document gets its own folder of page images (data/pages/<collection>/), so documents can no longer
overwrite each other's pages.
"""
import hashlib
import re
import shutil
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import chromadb

from . import config


@dataclass
class Document:
    name: str
    collection: str
    source: str
    pages: int
    added: str


def collection_name_for(name: str) -> str:
    """A valid, unique ChromaDB collection name for any document name (letters, digits, '_', 3-63 chars)."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "document"
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"doc_{slug}_{digest}"


class Library:
    def __init__(self, data_dir: Path | str = config.DATA_DIR):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.dir / "library.db", check_same_thread=False)
        self._db.execute("""CREATE TABLE IF NOT EXISTS documents (
                                name TEXT PRIMARY KEY, collection TEXT UNIQUE NOT NULL,
                                source TEXT, pages INTEGER DEFAULT 0, added TEXT)""")
        self._db.commit()
        self._chroma = chromadb.PersistentClient(path=str(self.dir / "vectors"))

    # --- catalogue -------------------------------------------------------------------------------
    def documents(self) -> list[Document]:
        with self._lock:
            rows = self._db.execute(
                "SELECT name, collection, source, pages, added FROM documents ORDER BY added").fetchall()
        return [Document(*r) for r in rows]

    def get(self, name: str) -> Document:
        with self._lock:
            row = self._db.execute("SELECT name, collection, source, pages, added FROM documents WHERE name = ?",
                                   (name,)).fetchone()
        if row is None:
            raise KeyError(f"No document called {name!r} in the library")
        return Document(*row)

    def create(self, name: str, source: str):
        """Registers a new document and returns its (empty) ChromaDB collection."""
        name = name.strip()
        if not name:
            raise ValueError("Give the document a name")
        coll_name = collection_name_for(name)
        with self._lock:
            try:
                self._db.execute("INSERT INTO documents (name, collection, source, added) VALUES (?, ?, ?, ?)",
                                 (name, coll_name, source, datetime.now().isoformat(timespec="seconds")))
                self._db.commit()
            except sqlite3.IntegrityError:
                raise ValueError(f"A document called {name!r} is already in the library") from None
        self.pages_dir(name).mkdir(parents=True, exist_ok=True)
        # hnsw:space=cosine: nomic embeddings are compared by cosine similarity
        return self._chroma.get_or_create_collection(coll_name, embedding_function=None,
                                                     metadata={"hnsw:space": "cosine"})

    def set_page_count(self, name: str, pages: int) -> None:
        with self._lock:
            self._db.execute("UPDATE documents SET pages = ? WHERE name = ?", (pages, name))
            self._db.commit()

    def collection(self, name: str):
        return self._chroma.get_collection(self.get(name).collection, embedding_function=None)

    def delete(self, name: str) -> None:
        doc = self.get(name)
        try:
            self._chroma.delete_collection(doc.collection)
        except Exception:      # collection already gone (e.g. ingestion failed early)
            pass
        shutil.rmtree(self.dir / "pages" / doc.collection, ignore_errors=True)
        with self._lock:
            self._db.execute("DELETE FROM documents WHERE name = ?", (name,))
            self._db.commit()

    # --- page images -----------------------------------------------------------------------------
    def pages_dir(self, name: str) -> Path:
        return self.dir / "pages" / collection_name_for(name)

    def resolve(self, relative_path: str) -> Path:
        """Page image paths are stored relative to the data folder, so the folder can be moved."""
        return self.dir / relative_path
