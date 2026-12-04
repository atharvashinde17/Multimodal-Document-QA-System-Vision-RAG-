"""Relevance guard ("bouncer"): refuses early when even the best retrieved pages are not about the question.

It only runs when retrieval is weak (see config.WEAK_MATCH_SCORE). In evaluation, a 3B model used as a YES/NO
judge on every question also rejected some answerable ones, while the strict answering prompt refused all
off-topic questions by itself."""
from . import llm

GUARD_PROMPT = """Below are pages from a document and a question.

Pages:
{text}

Question: {question}

Do these pages contain information that answers the question, even partly or in different words?
Answer YES if they do. Answer NO only if the pages are about unrelated topics and cannot answer it.
Reply with one word: YES or NO."""


def parse_decision(reply: str) -> bool:
    reply = reply.strip().upper()
    return not reply.startswith("NO")


def is_relevant(question: str, text: str) -> bool:
    try:
        return parse_decision(llm.complete([{"role": "user",
                                             "content": GUARD_PROMPT.format(text=text, question=question)}]))
    except Exception:
        return True          # on a connection problem, let the answering step decide
