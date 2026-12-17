"""Offline Phase 1 demonstration using the original chatbot's sample PDF."""
from pathlib import Path

from agent_tools import build_tools
from retrieval import NO_MATCH, chunk_page


def main():
    sample = Path(__file__).with_name("tool-library.pdf")
    search, calc, listing = build_tools([sample])
    print("Loaded:", listing.invoke({}))
    for query, page in [("renewal", 1), ("repair", 2)]:
        result = search.invoke({"query": query})
        assert result.startswith(f"[tool-library.pdf, p. {page}]")
        assert result.count("[tool-library.pdf, p.") == 1
        print(result)
    missing = search.invoke({"query": "volcano"})
    assert missing == NO_MATCH
    print("No match:", missing)
    chunks = chunk_page(" ".join(map(str, range(320))), sample.name, 1)
    first, second = [doc.page_content.split() for doc in chunks]
    assert len(first) == len(second) == 180 and first[-40:] == second[:40]
    assert calc.invoke({"expression": "(12 + 3) * 4"}) == "60"
    for expression in ["1/0", "5+", "2**999", "__import__('os')", "True", "open('x')"]:
        assert calc.invoke({"expression": expression}).startswith("Error:")
    print("PASS: retrieval, citations, no match, chunk overlap and calculator.")


if __name__ == "__main__":
    main()
