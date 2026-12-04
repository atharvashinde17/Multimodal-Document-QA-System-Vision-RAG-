"""Intent router ("traffic cop"): decides which pipeline answers a question."""
import re

from . import llm

INTENTS = ("MATH", "SUMMARY", "FACTUAL")

ROUTER_PROMPT = """Analyze this user question: "{question}"
Categorize it into EXACTLY ONE of these three categories:
1. MATH - if it requires solving an equation, a physics problem, or a numerical calculation.
2. SUMMARY - if it asks for an overview, summary, or the main ideas of the whole document.
3. FACTUAL - if it asks for a specific fact, definition, value, or detail found on a specific page.

Reply ONLY with the category word."""


def parse_intent(reply: str) -> str:
    """First category word in the model's reply; FACTUAL if there is none."""
    match = re.search(r"\b(MATH|SUMMARY|FACTUAL)\b", reply.upper())
    return match.group(1) if match else "FACTUAL"


def classify(question: str) -> str:
    try:
        return parse_intent(llm.complete([{"role": "user", "content": ROUTER_PROMPT.format(question=question)}]))
    except Exception:
        return "FACTUAL"
