import re

import pytest
from PIL import Image

from vision_rag.ingest import ingest, load_pages
from vision_rag.library import collection_name_for


@pytest.mark.parametrize("name", ["Physics 101", "a", "Ünïcødé — notes!!", "x" * 300, "../../etc", "   "])
def test_collection_names_are_always_valid(name):
    coll = collection_name_for(name)
    assert re.fullmatch(r"[a-z0-9_]{3,63}", coll)
    assert coll[0].isalnum() and coll[-1].isalnum()


def test_collection_names_are_unique():
    assert collection_name_for("Physics 101") != collection_name_for("physics_101")


def test_load_pages_reads_pdf_text_and_images(sample_pdf):
    pages = load_pages(sample_pdf, dpi=50)
    assert [p[0] for p in pages] == [1, 2, 3]
    assert "8960" in pages[1][2]
    assert all(isinstance(p[1], Image.Image) for p in pages)


def test_unsupported_file_is_rejected_before_anything_is_stored(tmp_path, library, model):
    bad = tmp_path / "notes.docx"
    bad.write_text("x")
    with pytest.raises(ValueError, match="Unsupported"):
        ingest(library, "Notes", bad)
    assert library.documents() == []


def test_two_documents_keep_their_own_page_images(tmp_path, library, model, sample_pdf):
    """Regression test: the original version saved every document's pages as temp_page_N.jpg."""
    photo = tmp_path / "board.png"
    Image.new("RGB", (400, 300), "white").save(photo)
    ingest(library, "Notes", sample_pdf)
    ingest(library, "Board photo", photo)

    first = library.collection("Notes").get(ids=["page_1"])["metadatas"][0]["image"]
    second = library.collection("Board photo").get(ids=["page_1"])["metadatas"][0]["image"]
    assert first != second
    assert library.resolve(first).exists() and library.resolve(second).exists()
    assert {d.name: d.pages for d in library.documents()} == {"Notes": 3, "Board photo": 1}


def test_duplicate_names_are_rejected(library, model, sample_pdf):
    ingest(library, "Notes", sample_pdf)
    with pytest.raises(ValueError, match="already"):
        ingest(library, "Notes", sample_pdf)


def test_delete_removes_vectors_and_images(library, model, sample_pdf):
    ingest(library, "Notes", sample_pdf)
    folder = library.pages_dir("Notes")
    assert any(folder.iterdir())
    library.delete("Notes")
    assert library.documents() == [] and not folder.exists()


def test_failed_ingestion_leaves_nothing_behind(library, model, sample_pdf, monkeypatch):
    from vision_rag import llm

    def broken(*args, **kwargs):
        raise ConnectionError("Ollama is not running")
    monkeypatch.setattr(llm, "complete", broken)
    with pytest.raises(ConnectionError):
        ingest(library, "Notes", sample_pdf)
    assert library.documents() == []
