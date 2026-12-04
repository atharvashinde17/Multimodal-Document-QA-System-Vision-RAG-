"""Relevance guard ("bouncer"): refuses early when the retrieved pages are not about the question."""
from . import llm

GUARD_PROMPT = """Analyze the following document text and the user's request.

Document text:
{text}

User request: {question}

Task: Does the document text contain the specific topic, concept, or information requested by the user?
If the user asks about a topic like "letter writing" and the text is about something completely different
like "frogs", the answer is NO.

Reply ONLY with the exact word YES or NO."""


def parse_decision(reply: str) -> bool:
    reply = reply.strip().upper()
    return not reply.startswith("NO")


def is_relevant(question: str, text: str) -> bool:
    try:
        return parse_decision(llm.complete([{"role": "user",
                                             "content": GUARD_PROMPT.format(text=text, question=question)}]))
    except Exception:
        return True          # on a connection problem, let the answering step decide
