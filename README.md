# Multimodal Document QA System (Vision RAG)

[![tests](https://github.com/atharvashinde17/Multimodal-Document-QA-System-Vision-RAG-/actions/workflows/tests.yml/badge.svg)](https://github.com/atharvashinde17/Multimodal-Document-QA-System-Vision-RAG-/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5--VL-black?logo=ollama)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20search-orange)
![Gradio](https://img.shields.io/badge/Gradio-web%20UI-F97316?logo=gradio&logoColor=white)

Ask questions about **PDFs and photos of documents**, including pages that are only images: scanned notes,
tables, charts. Every page is read by a **vision-language model** running locally through Ollama, indexed in
**ChromaDB**, and answered by a **retrieval-augmented generation (RAG)** pipeline. Each answer shows the
pages it came from. Nothing leaves your computer.

> **Demo GIF and evaluation results:** _being recorded, coming soon._

## Features

- **Vision-first indexing.** Each page is rendered, cleaned with OpenCV, and described by a vision-language
  model (Qwen2.5-VL 3B). The description is stored together with the page's exact PDF text, so pages that
  are only images (scans, tables, charts) become searchable too.
- **OpenCV pre-processing.** Shadow removal (background division) and contrast boosting (CLAHE) for photos
  and scans taken in uneven light.
- **Semantic retrieval.** `nomic-embed-text` embeddings with task prefixes, cosine search in ChromaDB, and
  one collection per document.
- **Query routing.** The model classifies each question as a fact lookup, a calculation or a summary, and
  each type has its own pipeline.
- **Hallucination guard.** Before answering a factual question, a relevance check confirms that the
  retrieved pages actually cover it. Otherwise the answer is *"The answer isn't available in the document."*
- **Exact maths through code.** For calculations, the model writes Python using the numbers on the page.
  The code runs in a **restricted sandbox**, and if it fails, the error is shown to the model, which fixes
  its code (up to 3 attempts).
- **Long documents.** Summaries of long documents are built map-reduce style: parts are summarised first,
  then combined.
- **Two interfaces.** A web app (Gradio) with streaming answers, a library manager and thumbnails of the
  source pages, plus the original command-line menu.
- **Tested.** 26 unit tests run with a fake model, so they need no GPU. GitHub Actions runs them on Linux
  and Windows for every push.

## How it works

```mermaid
flowchart TB
    subgraph Ingestion
        A["PDF or photo"] --> B["Render pages<br/>(PyMuPDF)"]
        B --> C["OpenCV clean-up<br/>shadow removal, CLAHE"]
        C --> D["Vision model describes<br/>the page (Qwen2.5-VL)"]
        B --> E["Exact PDF text"]
        D & E --> F["Embed page<br/>(nomic-embed-text)"]
        F --> G[("ChromaDB<br/>one collection per document")]
    end
    subgraph Answering
        Q["Question"] --> R{"Router"}
        R -->|SUMMARY| S["All pages, map-reduce"] --> V
        R -->|FACTUAL / MATH| T["Top-k page search"] --> U{"Relevance guard<br/>(factual)"}
        G -.-> T
        U -->|off-topic| N["'The answer isn't available<br/>in the document.'"]
        U -->|on-topic| V["Vision model answers from<br/>page images + text"]
        V -->|MATH| W["Python in sandbox,<br/>self-healing retries"]
        V --> X["Answer + source pages"]
        W --> X
    end
```

## Quick start

1. **Install [Ollama](https://ollama.com/download)** and download the two models (about 3.5 GB):
   ```bash
   ollama pull qwen2.5vl:3b
   ollama pull nomic-embed-text
   ```
   A GPU with 6 GB of memory is enough. Without a GPU, Ollama runs on the CPU, more slowly.
2. **Install the Python packages** (Python 3.10–3.12):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Start the web app** and open http://127.0.0.1:7860:
   ```bash
   python app.py
   ```
   In **Library**, add a PDF or photo. Try `samples/physics_notes.pdf`. Then ask questions in **Chat**.

The command-line version is `python main.py`.

## Project structure

```
vision_rag/
├── config.py       # all settings (models, folders, retrieval and sandbox limits); env overrides
├── llm.py          # Ollama chat, streaming and embeddings
├── preprocess.py   # OpenCV shadow removal and contrast enhancement
├── library.py      # document catalogue (SQLite), ChromaDB collections, page images per document
├── ingest.py       # vision-first ingestion of PDFs and photos
├── retrieval.py    # semantic page search
├── router.py       # question routing: FACTUAL / MATH / SUMMARY
├── guard.py        # relevance check against hallucinated answers
├── sandbox.py      # restricted subprocess for model-written calculator code
└── qa.py           # the answering pipeline (streams partial answers)
app.py              # web interface (Gradio)
main.py             # command-line interface
eval/               # sample document generator, question set, evaluation script
samples/            # physics_notes.pdf: text, a table and a chart as images, a shadowed scanned page
tests/              # unit tests with a fake model (no Ollama needed)
```

## Configuration

Settings live in `vision_rag/config.py`. The most useful ones can be set as environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `VRAG_VISION_MODEL` | `qwen2.5vl:3b` | Any Ollama vision model, e.g. `qwen2.5vl:7b` for better answers |
| `VRAG_EMBEDDING_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `VRAG_DATA_DIR` | `./data` | Where documents, vectors and page images are stored |
| `VRAG_PAGE_DPI` | `150` | Resolution used to render PDF pages |
| `VRAG_ENHANCE` | `1` | Set to `0` to send pages to the model without OpenCV clean-up |

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests replace the vision model with a scripted fake. They cover:
- the sandbox: it blocks files, shell commands, network access and other imports, and stops infinite loops;
- ingestion and the library: unique page folders per document, rejected file types, clean-up after failures;
- the answering pipeline: routing, the relevance guard, the self-healing calculator, summaries and streaming.

## Calculator sandbox

Model-written code runs in a separate Python process. That process:
- starts in isolated mode, in an empty temporary folder, with a minimal environment and a 10-second time limit;
- can only import standard maths modules (`math`, `statistics`, `fractions`, `decimal`, …);
- has a Python audit hook, which the code cannot remove, that blocks opening files, starting processes,
  network access and deleting files.

This prevents accidental or naive misuse by the model. It is not a hardened security boundary: a
multi-user deployment should also run it in a container without network access.

## Limitations

- A 3B model on a laptop GPU is fast, but it can misread dense tables or small print. Larger models
  (`qwen2.5vl:7b`) are more accurate if your GPU has the memory.
- The OpenCV clean-up converts pages to grayscale. That helps scans but hides colour, so questions like
  "which bar is red?" can fail. `VRAG_ENHANCE=0` turns it off.
- Indexing is slow: every page is described by the vision model once, when the document is added.
- It is designed for one user on their own machine.
