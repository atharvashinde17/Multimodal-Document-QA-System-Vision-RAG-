"""Question answering: route the question, retrieve pages, guard against off-topic questions, and answer.

`ask_stream` yields the same Answer object again and again while it is being filled in, so the web app
and the command line can show the answer as it is generated.
"""
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from . import config, guard, llm, retrieval, router, sandbox
from .library import Library


@dataclass
class Answer:
    question: str
    intent: str = ""
    text: str = ""
    pages: list[int] = field(default_factory=list)        # pages the answer is based on
    images: list[str] = field(default_factory=list)       # their images (absolute paths)
    code: str | None = None                               # calculator code (MATH)
    calc_output: str | None = None
    calc_error: str | None = None
    refused: bool = False
    status: str = ""                                      # what the pipeline is doing right now


STRICT_RULES = f"""CRITICAL RULES:
1. Your ONLY source of truth is the provided document pages (images and text below).
2. If the requested topic or answer is NOT explicitly present in them, reply EXACTLY with:
   "{config.NOT_FOUND}"
3. Do NOT bend the text to fit the question, and do NOT use outside knowledge.
4. Answer only the latest question; ignore earlier topics in the conversation."""

FACTUAL_PROMPT = """You are a precise question-answering assistant for documents.
{rules}
Keep the answer short and mention the page number(s) it comes from.

Document pages:
{context}"""

MATH_PROMPT = """You are a strict math and physics expert. Look at the provided document pages.
To answer the latest question you MUST write a Python script that calculates the exact answer.

RULES:
1. Take the numbers and formulas ONLY from the provided pages and the question.
2. Use only Python's standard library (math, statistics, fractions, decimal). No numpy, no files, no input().
3. End the script with print() of the final numerical answer and its unit.
4. Put the code inside ```python and ``` markers.
5. Do NOT compute the answer yourself; let the code do it.
6. If the required numbers or formulas are NOT in the pages or the question, reply exactly with
   "{not_found}" and write no code.

Document pages:
{context}"""

SUMMARY_PROMPT = """You are a careful assistant. Answer the user's request using ONLY the content below.
If the request cannot be answered from it, reply exactly with "{not_found}".

Content:
{content}"""

CHUNK_PROMPT = "Summarise the key points of these document pages in a few bullet points:\n\n{content}"

FIX_PROMPT = """Your previous Python code failed with this error:
{error}
Rewrite the code to fix it, using only the standard library. Put it inside ```python and ``` markers.
Output only the fixed code."""


def _history(history: list[dict]) -> list[dict]:
    return history[-2 * config.HISTORY_TURNS:]


def _context(hits: list[retrieval.Hit]) -> str:
    return "\n\n".join(f"=== PAGE {h.page} ===\n{h.text}" for h in hits)


def extract_code(text: str) -> str | None:
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else None


def is_refusal(text: str) -> bool:
    return "isn't available in the document" in text or "is not available in the document" in text


def ask_stream(library: Library, document: str, question: str, history: list[dict]) -> Iterator[Answer]:
    collection = library.collection(document)
    ans = Answer(question=question, status="Choosing how to answer...")
    yield ans
    ans.intent = router.classify(question)

    if ans.intent == "SUMMARY":
        yield from _summary(collection, question, history, ans)
        return

    ans.status = "Searching the document..."
    yield ans
    hits = retrieval.search(collection, question)
    if not hits:
        ans.text, ans.refused, ans.status = config.NOT_FOUND, True, ""
        yield ans
        return
    context_hits = sorted(hits[:config.CONTEXT_PAGES], key=lambda h: h.page)

    if ans.intent == "FACTUAL" and hits[0].score < config.WEAK_MATCH_SCORE:
        ans.status = "Checking that the document covers this..."
        yield ans
        if not guard.is_relevant(question, _context(context_hits)):
            ans.text, ans.refused, ans.status = config.NOT_FOUND, True, ""
            yield ans
            return

    ans.pages = [h.page for h in context_hits]
    ans.images = [str(library.resolve(h.image)) for h in context_hits]
    model_images = [str(library.resolve(h.model_image)) for h in context_hits]
    if ans.intent == "MATH":
        system = MATH_PROMPT.format(not_found=config.NOT_FOUND, context=_context(context_hits))
    else:
        system = FACTUAL_PROMPT.format(rules=STRICT_RULES, context=_context(context_hits))
    messages = ([{"role": "system", "content": system}] + _history(history)
                + [{"role": "user", "content": f"Latest question: {question}", "images": model_images}])

    ans.status = "Writing the answer..."
    for piece in llm.stream(messages, temperature=0.0):
        ans.text += piece
        yield ans
    ans.refused = is_refusal(ans.text)

    if ans.intent == "MATH" and not ans.refused:
        ans.status = "Running the calculation..."
        yield ans
        _calculate(ans, messages)
        if ans.calc_output is not None:
            ans.text += f"\n\n**Calculator result:** {ans.calc_output}"
        elif ans.calc_error:
            ans.text += f"\n\n**Calculator failed:** {ans.calc_error}"
    ans.status = ""
    yield ans


def _calculate(ans: Answer, messages: list[dict]) -> None:
    reply = ans.text
    for attempt in range(1, config.MAX_FIX_ATTEMPTS + 1):
        code = extract_code(reply)
        if code is None:
            ans.calc_error = "the model did not write a Python code block"
            return
        ans.code = code
        result = sandbox.run_python(code)
        if result.ok and result.output:
            ans.calc_output, ans.calc_error = result.output, None
            return
        ans.calc_error = result.error or "the code printed nothing"
        if attempt < config.MAX_FIX_ATTEMPTS:      # self-healing: show the model its error
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": FIX_PROMPT.format(error=ans.calc_error)}]
            reply = llm.complete(messages, temperature=0.0)


def _summary(collection, question: str, history: list[dict], ans: Answer) -> Iterator[Answer]:
    pages = retrieval.all_pages(collection)
    if not pages:
        ans.text, ans.refused, ans.status = config.NOT_FOUND, True, ""
        yield ans
        return
    content = _context(pages)
    if len(content) > config.SUMMARY_CHUNK_CHARS:
        # map-reduce: summarise groups of pages, then answer from the partial summaries
        chunks, current = [], []
        for page in pages:
            if current and len(_context(current + [page])) > config.SUMMARY_CHUNK_CHARS:
                chunks.append(current)
                current = []
            current.append(page)
        chunks.append(current)
        partial = []
        for i, chunk in enumerate(chunks, 1):
            ans.status = f"Summarising part {i} of {len(chunks)}..."
            yield ans
            partial.append(f"Pages {chunk[0].page}-{chunk[-1].page}:\n" + llm.complete(
                [{"role": "user", "content": CHUNK_PROMPT.format(content=_context(chunk))}]))
        content = "\n\n".join(partial)
    ans.pages = [p.page for p in pages]
    messages = ([{"role": "system", "content": SUMMARY_PROMPT.format(not_found=config.NOT_FOUND, content=content)}]
                + _history(history) + [{"role": "user", "content": f"Latest request: {question}"}])
    ans.status = "Writing the summary..."
    for piece in llm.stream(messages, temperature=0.3):
        ans.text += piece
        yield ans
    ans.refused = is_refusal(ans.text)
    ans.status = ""
    yield ans


def ask(library: Library, document: str, question: str, history: list[dict]) -> Answer:
    """Blocking version of ask_stream."""
    ans = None
    for ans in ask_stream(library, document, question, history):
        pass
    return ans
