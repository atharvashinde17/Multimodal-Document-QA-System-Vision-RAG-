"""Intent router ("traffic cop"): decides which pipeline answers a question."""
import re

from . import llm

INTENTS = ("MATH", "SUMMARY", "FACTUAL")

ROUTER_PROMPT = """Analyze this user question: "{question}"
Categorize it into EXACTLY ONE of these three categories:
1. MATH - only if the user wants a number calculated: values must be plugged into a formula or an
   equation solved. Asking what a formula or law IS does not count as MATH.
2. SUMMARY - if it asks for an overview, summary, or the main ideas of the whole document.
3. FACTUAL - for everything else: a fact, definition, formula, value, or detail from the document.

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
