"""Shared fixtures. The model is replaced by a fake, so the tests run without Ollama or a GPU."""
import hashlib
import re
import sys
from pathlib import Path

import pymupdf as fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision_rag import llm  # noqa: E402
from vision_rag.library import Library  # noqa: E402

DIM = 64


def fake_embedding(text: str) -> list[float]:
    """Bag-of-words hashed into 64 dimensions: similar words give similar vectors."""
    vec = [0.0] * DIM
    for word in re.findall(r"[a-z]+", text.lower().replace("search_document", "").replace("search_query", "")):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return vec if any(vec) else [1.0] + [0.0] * (DIM - 1)


class FakeModel:
    """Scripted replies: page descriptions, routing, guard decisions and answers."""

    def __init__(self):
        self.answer = "The answer is on page 1."
        self.guard = "YES"
        self.intent = "FACTUAL"
        self.fixes = []            # replies to "fix your code" requests, in order

    def complete(self, messages, temperature=0.0):
        prompt = messages[-1]["content"]
        if "Describe everything on this page" in prompt:
            return "A page about " + Path(messages[-1]["images"][0]).stem
        if "Categorize it into EXACTLY ONE" in prompt:
            return self.intent
        if "Reply ONLY with the exact word YES or NO" in prompt:
            return self.guard
        if "previous Python code failed" in prompt:
            return self.fixes.pop(0)
        return self.answer

    def stream(self, messages, temperature=0.0):
        for i in range(0, len(self.answer), 7):
            yield self.answer[i:i + 7]


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(llm, "complete", fake.complete)
    monkeypatch.setattr(llm, "stream", fake.stream)
    monkeypatch.setattr(llm, "embed_documents", lambda texts: [fake_embedding(t) for t in texts])
    monkeypatch.setattr(llm, "embed_query", fake_embedding)
    return fake


@pytest.fixture
def library(tmp_path):
    return Library(tmp_path / "data")


@pytest.fixture
def sample_pdf(tmp_path):
    """3-page PDF: kinematics, densities, rainfall."""
    path = tmp_path / "notes.pdf"
    doc = fitz.open()
    for text in ["Kinematics: v = u + a t, where u is the initial velocity.",
                 "Density of copper is 8960 kg per cubic metre. Density of gold is 19300.",
                 "Rainfall in July was 890 mm, the highest of the monsoon."]:
        doc.new_page().insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    return path
