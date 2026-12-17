"""Run from the repository root with python evaluate.py or python evaluate.py --offline."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from agent import ask, build_graph
from agent_tools import build_tools
from providers import settings

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "tool-library.pdf"
SEARCH = "search_documents"
CASES = [
    ("How long is the standard loan period?", SEARCH, 1),
    ("Where does the due date appear?", SEARCH, 1),
    ("How many days does a renewal add?", SEARCH, 1),
    ("When must members request a renewal?", SEARCH, 1),
    ("Can a tool with a waiting list be renewed?", SEARCH, 1),
    ("Which counter accepts returns?", SEARCH, 2),
    ("What do staff check before closing the loan?", SEARCH, 2),
    ("What colour is the repair tag?", SEARCH, 2),
    ("What should I describe on the repair tag?", SEARCH, 2),
    ("Who should receive a damaged tool directly?", SEARCH, 2),
    ("What is the membership fee in euros?", SEARCH, None),
    ("Which PDFs are loaded?", "list_documents", None),
    ("Calculate 9 + 4.", "calculator", None),
    ("Compute (18 * 3) / 2.", "calculator", None),
    ("Hello! Just greet me.", None, None),
]


def score(calls, answer, expected, page):
    correct = set(calls) == ({expected} if expected else set())
    cited = None if page is None else f"[{PDF.name}, p. {page}]" in answer
    return correct, cited


def rate(values):
    return f"{sum(values)}/{len(values)} ({sum(values)/len(values):.1%})"


def run(offline):
    rows = []
    tools, citations = [], []
    if offline:
        lookup = build_tools([PDF])[0]
        label = "BM25Plus retrieval only"
    else:
        graph = build_graph([PDF])
        cfg = settings()
        label = cfg["LLM_PROVIDER"] + " / " + (cfg.get("WATSONX_MODEL_ID") if
            cfg["LLM_PROVIDER"] == "watsonx" else cfg.get("GROQ_MODEL") or "llama-3.3-70b-versatile")
    for i, (query, expected, page) in enumerate(CASES):
        if offline:
            if not page:
                continue
            answer = lookup.invoke({"query": query}).split("]")[0] + "]"
            calls = []
        else:
            answer, calls = ask(graph, query, str(i))
        correct, cited = score(calls, answer, expected, page)
        tools.append(correct)
        if page:
            citations.append(cited)
        clean = answer.replace("|", "/").replace("\n", " ").replace("<", "&lt;")
        observed = "n/a" if offline else ", ".join(calls) or "direct"
        rows.append(f"| {query} | {expected or 'direct'} | {observed} | {page or '-'} | {clean} |")
    summary = ([f"Top-ranked passage on expected page — {rate(citations)}"] if offline else
               [f"Tool selection — {rate(tools)}", f"Correct page present — {rate(citations)}"])
    lines = [f"# {label}", "", datetime.now(timezone.utc).isoformat(), "", *summary, "",
             "| Question | Expected tool | Requested | Page | First source or answer |",
             "|---|---|---|---|---|", *rows]
    path = ROOT / "eval" / ("retrieval.md" if offline else "results.md")
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*summary, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    try:
        run(parser.parse_args().offline)
    except Exception as exc:
        raise SystemExit(f"Evaluation incomplete ({type(exc).__name__}). Check configuration and network.") from None
