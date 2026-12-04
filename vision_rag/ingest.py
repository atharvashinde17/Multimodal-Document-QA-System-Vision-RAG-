"""Vision-first ingestion: every page is rendered, cleaned with OpenCV, described by the vision model, and
indexed together with its exact PDF text."""
from collections.abc import Callable
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from PIL import Image

from . import config, llm, preprocess
from .library import Library

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg"}
INDEX_PROMPT = ("Describe everything on this page in detail. Include all text, numbers, formulas, tables, "
                "diagrams, charts and headings.")


def load_pages(path: str | Path, dpi: int | None = None) -> list[tuple[int, Image.Image, str]]:
    """Returns (page number, page image, exact text) for each page of a PDF, or one entry for a photo."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type {ext!r}; use PDF, PNG or JPG")
    if ext == ".pdf":
        pages = []
        with fitz.open(path) as pdf:
            for i, page in enumerate(pdf):
                pix = page.get_pixmap(dpi=dpi or config.PAGE_DPI)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                pages.append((i + 1, image, page.get_text().strip()))
        if not pages:
            raise ValueError("The PDF has no pages")
        return pages
    return [(1, Image.open(path).convert("RGB"), "")]


def build_page_document(raw_text: str, description: str) -> str:
    """The text stored and searched for a page: exact PDF text plus the model's description."""
    raw = raw_text or "(no text layer: photo or scanned page)"
    return f"--- EXACT RAW TEXT ---\n{raw}\n\n--- AI VISUAL DESCRIPTION ---\n{description}"


def ingest(library: Library, name: str, path: str | Path,
           progress: Callable[[int, int, str], None] | None = None) -> int:
    """Adds a document to the library and returns its number of pages. Nothing is kept if it fails."""
    name = name.strip()
    pages = load_pages(path)                       # fails before anything is written for bad files
    collection = library.create(name, source=Path(path).name)
    folder = library.pages_dir(name)
    try:
        for done, (page_num, image, raw_text) in enumerate(pages):
            if progress:
                progress(done, len(pages), f"Reading page {page_num} of {len(pages)}")
            original = folder / f"page_{page_num}.png"
            for_model = folder / f"page_{page_num}_model.png"
            preprocess.limit_size(image).save(original)
            preprocess.prepare_for_model(image).save(for_model)

            description = llm.complete([{"role": "user", "content": INDEX_PROMPT, "images": [str(for_model)]}])
            document = build_page_document(raw_text, description)
            collection.add(ids=[f"page_{page_num}"], documents=[document],
                           embeddings=llm.embed_documents([document]),
                           metadatas=[{"page": page_num,
                                       "image": str(original.relative_to(library.dir).as_posix()),
                                       "model_image": str(for_model.relative_to(library.dir).as_posix())}])
        library.set_page_count(name, len(pages))
    except BaseException:
        library.delete(name)
        raise
    if progress:
        progress(len(pages), len(pages), "Done")
    return len(pages)
