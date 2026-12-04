"""Evaluates the whole pipeline on samples/physics_notes.pdf with eval/questions.json.

    python eval/make_sample_doc.py     # once
    python eval/run_eval.py            # writes eval/results.md and eval/results.json

Measures: routing accuracy, retrieval hit@1 / hit@3 (is the correct page among the top results),
answer accuracy (expected text, or a number within 1%), refusals of out-of-scope questions,
and the time per question. Uses its own data folder (eval/.data), not your library.
"""
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VRAG_DATA_DIR", str(ROOT / "eval" / ".data"))

from vision_rag import config, qa, retrieval  # noqa: E402
from vision_rag.ingest import ingest  # noqa: E402
from vision_rag.library import Library  # noqa: E402

DOC = "Physics notes (eval)"
SAMPLE = ROOT / "samples" / "physics_notes.pdf"


def numbers_in(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)]


def judge(item: dict, ans: qa.Answer) -> bool:
    text = ans.text.lower()
    if item.get("refuse"):
        return ans.refused
    if ans.refused:
        return False
    if "contains" in item:
        return any(c.lower() in text for c in item["contains"])
    if "number" in item:
        source = ans.calc_output if ans.calc_output else ans.text
        return any(abs(n - item["number"]) <= 0.01 * abs(item["number"]) for n in numbers_in(source))
    if "topics" in item:
        return sum(t in text for t in item["topics"]) >= 4
    return False


def main():
    shutil.rmtree(os.environ["VRAG_DATA_DIR"], ignore_errors=True)
    library = Library(os.environ["VRAG_DATA_DIR"])
    t0 = time.time()
    pages = ingest(library, DOC, SAMPLE, progress=lambda d, n, m: print(" ", m))
    ingest_s = time.time() - t0
    collection = library.collection(DOC)
    items = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))

    rows = []
    for item in items:
        hits = retrieval.search(collection, item["q"])
        t = time.time()
        ans = qa.ask(library, DOC, item["q"], [])
        row = {"question": item["q"], "expected_intent": item.get("intent"), "intent": ans.intent,
               "expected_page": item.get("page"), "retrieved": [h.page for h in hits],
               "answer": ans.text, "calc_output": ans.calc_output, "refused": ans.refused,
               "correct": judge(item, ans), "seconds": round(time.time() - t, 1)}
        rows.append(row)
        print(("PASS" if row["correct"] else "FAIL"), f"{row['seconds']:5.1f}s", ans.intent, item["q"])

    in_scope = [r for r in rows if r["expected_intent"]]
    paged = [r for r in rows if r["expected_page"]]
    out_scope = [r for r in rows if not r["expected_intent"]]
    summary = {
        "model": config.VISION_MODEL, "embedding_model": config.EMBEDDING_MODEL,
        "pages": pages, "ingest_seconds": round(ingest_s, 1),
        "routing": [sum(r["intent"] == r["expected_intent"] for r in in_scope), len(in_scope)],
        "hit@1": [sum(r["retrieved"][:1] == [r["expected_page"]] for r in paged), len(paged)],
        "hit@3": [sum(r["expected_page"] in r["retrieved"][:3] for r in paged), len(paged)],
        "answers_in_scope": [sum(r["correct"] for r in in_scope), len(in_scope)],
        "refusals_out_of_scope": [sum(r["correct"] for r in out_scope), len(out_scope)],
        "false_refusals": sum(r["refused"] for r in in_scope),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1),
    }
    (ROOT / "eval" / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2),
                                                 encoding="utf-8")
    write_markdown(summary, rows)
    print(json.dumps(summary, indent=2))


def write_markdown(s: dict, rows: list[dict]) -> None:
    pct = lambda p: f"{p[0]}/{p[1]} ({100 * p[0] / p[1]:.0f}%)"  # noqa: E731
    lines = [f"# Evaluation results\n",
             f"Document: `samples/physics_notes.pdf` ({s['pages']} pages). Models: `{s['model']}` (vision), "
             f"`{s['embedding_model']}` (embeddings). Indexing took {s['ingest_seconds']} s.\n",
             "| Metric | Result |", "|---|---|",
             f"| Routing accuracy | {pct(s['routing'])} |",
             f"| Retrieval hit@1 | {pct(s['hit@1'])} |",
             f"| Retrieval hit@3 | {pct(s['hit@3'])} |",
             f"| Correct answers (in-scope questions) | {pct(s['answers_in_scope'])} |",
             f"| Correct refusals (out-of-scope questions) | {pct(s['refusals_out_of_scope'])} |",
             f"| False refusals (in-scope questions refused) | {s['false_refusals']} |",
             f"| Mean time per question | {s['mean_seconds']} s |",
             "\n## Per question\n", "| | Question | Route | Pages retrieved | Answer |", "|---|---|---|---|---|"]
    for r in rows:
        answer = (r["calc_output"] or r["answer"]).replace("\n", " ").replace("|", "/")
        answer = answer[:140] + ("…" if len(answer) > 140 else "")
        lines.append(f"| {'✅' if r['correct'] else '❌'} | {r['question']} | {r['intent']} | "
                     f"{', '.join(map(str, r['retrieved']))} | {answer} |")
    (ROOT / "eval" / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
