from vision_rag import config, qa
from vision_rag.guard import parse_decision
from vision_rag.ingest import ingest
from vision_rag.router import parse_intent


def test_router_parsing():
    assert parse_intent("MATH") == "MATH"
    assert parse_intent("Category: summary.") == "SUMMARY"
    assert parse_intent("I think this is a factual question") == "FACTUAL"
    assert parse_intent("no idea") == "FACTUAL"


def test_guard_parsing():
    assert parse_decision("YES") and parse_decision(" yes, it does")
    assert not parse_decision("NO") and not parse_decision("No.")


def test_factual_answer_uses_the_right_page(library, model, sample_pdf):
    ingest(library, "Notes", sample_pdf)
    model.answer = "Copper has a density of 8960 kg/m³ (page 2)."
    ans = qa.ask(library, "Notes", "What is the density of copper?", [])
    assert ans.intent == "FACTUAL" and not ans.refused
    assert ans.pages[0] == 2 or 2 in ans.pages
    assert "8960" in ans.text and len(ans.images) == len(ans.pages)


def test_guard_refuses_off_topic_questions(library, model, sample_pdf):
    ingest(library, "Notes", sample_pdf)
    model.guard = "NO"
    ans = qa.ask(library, "Notes", "Who won the 2018 World Cup?", [])
    assert ans.refused and ans.text == config.NOT_FOUND and ans.pages == []


def test_math_runs_code_and_heals_errors(library, model, sample_pdf):
    ingest(library, "Notes", sample_pdf)
    model.intent = "MATH"
    model.answer = "```python\nprint(0.5 * 2 * 5 ** 2 / 0)\n```"                 # buggy first attempt
    model.fixes = ["```python\nu, a, t = 0, 2, 5\nprint(u * t + 0.5 * a * t ** 2, 'm')\n```"]
    ans = qa.ask(library, "Notes", "A car starts from rest at 2 m/s^2 for 5 s. Distance?", [])
    assert ans.intent == "MATH"
    assert ans.calc_output == "25.0 m" and ans.calc_error is None
    assert "Calculator result:** 25.0 m" in ans.text


def test_summary_covers_all_pages(library, model, sample_pdf):
    ingest(library, "Notes", sample_pdf)
    model.intent = "SUMMARY"
    model.answer = "The notes cover kinematics, densities and rainfall."
    ans = qa.ask(library, "Notes", "Summarise the document", [])
    assert ans.pages == [1, 2, 3] and "densities" in ans.text


def test_stream_yields_partial_answers(library, model, sample_pdf):
    ingest(library, "Notes", sample_pdf)
    model.answer = "A fairly long answer that arrives in several pieces."
    texts = [a.text for a in qa.ask_stream(library, "Notes", "What is u?", [])]
    assert len({t for t in texts if t}) > 2 and texts[-1] == model.answer
