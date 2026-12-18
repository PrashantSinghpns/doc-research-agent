from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import LIMIT, MAX_STEPS, ask, build_graph
from agent_tools import build_tools, calculator
from providers import ConfigError, make_model
from retrieval import NO_MATCH, chunk_page, search, build_index

PDF = Path(__file__).resolve().parents[1] / "tool-library.pdf"


class ScriptedChat:
    def __init__(self, *script):
        self.script = iter(script)
        self.inputs = []

    def bind_tools(self, tools):
        self.names = {tool.name for tool in tools}
        return self

    def invoke(self, messages):
        self.inputs.append(messages)
        return next(self.script)


def call(name="search_documents", **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "test"}])


def test_retrieve():
    find, _, listing = build_tools([PDF])
    assert listing.invoke({}) == PDF.name
    assert find.invoke({"query": "REPAIR!"}).startswith("[tool-library.pdf, p. 2]")
    for query in ["volcano", "the", ""]:
        assert find.invoke({"query": query}) == NO_MATCH


def test_chunks_and_limit():
    docs = chunk_page(" ".join(map(str, range(320))), "a.pdf", 3)
    a, b = [d.page_content.split() for d in docs]
    assert len(a) == len(b) == 180 and a[-40:] == b[:40]
    assert docs[1].metadata == {"source": "a.pdf", "page": 3}
    many = [chunk_page("solar", f"{i}.pdf", 1)[0] for i in range(5)]
    assert search(build_index(many), "solar").count("p. 1]") == 3


@pytest.mark.parametrize("expr,result", [("(2+3)*4","20"), ("-2**2","-4"), ("7/2","3.5")])
def test_calc(expr, result):
    assert calculator.invoke({"expression": expr}) == result


@pytest.mark.parametrize("expr", ["1/0","5+", "2**999", "__import__('os')", "True",
                                  "open('x')", "().__class__", "1e999", "1"*201])
def test_unsafe(expr):
    assert calculator.invoke({"expression": expr}).startswith("Error:")


def test_routing_memory_and_isolation():
    model = ScriptedChat(call(query="renewal"),
                         AIMessage(content="Four days [tool-library.pdf, p. 1]"),
                         AIMessage(content="Hello"), AIMessage(content="Hi"))
    graph = build_graph([PDF], model)
    assert model.names == {"calculator", "search_documents", "list_documents"}
    first, calls = ask(graph, "How long is a renewal?", "a")
    assert "Four days" in first and calls == ["search_documents"]
    assert isinstance(model.inputs[1][-1], ToolMessage)
    assert "four-day" in model.inputs[1][-1].content
    assert ask(graph, "Say hello after that.", "a") == ("Hello", [])
    assert first in [m.content for m in model.inputs[2]]
    assert ask(graph, "Hello", "b") == ("Hi", [])
    assert len(model.inputs[3]) == 2
    assert isinstance(model.inputs[3][-1], HumanMessage)


@pytest.mark.parametrize("query,reply", [("repair","[tool-library.pdf, p. 1]"),
                                         ("repair","Use a tag"), ("volcano","It erupted")])
def test_unsupported(query, reply):
    graph = build_graph([PDF], ScriptedChat(call(query=query), AIMessage(content=reply)))
    assert ask(graph, query, "a")[0] == NO_MATCH


def test_limit_resets():
    model = ScriptedChat(*[call("list_documents") for _ in range(MAX_STEPS)],
                         AIMessage(content="Hi"))
    graph = build_graph([PDF], model)
    assert ask(graph, "Loop", "one")[0] == LIMIT
    assert ask(graph, "Hi", "one") == ("Hi", [])


def test_key():
    with pytest.raises(ConfigError, match="WATSONX_APIKEY"):
        make_model({"LLM_PROVIDER":"watsonx"})


def test_ui(monkeypatch):
    import app
    model = ScriptedChat(call("calculator", expression="2+2"), AIMessage(content="4"),
                         AIMessage(content="Welcome"))
    monkeypatch.setattr(app, "build_graph", lambda paths: build_graph(paths, model))
    session, history, rows, _, panel = app.update("2+2", [str(PDF)], None, [], [])
    assert panel == [[1,"calculator"]] and history[-1]["content"] == "4"
    assert app.update("Thanks", [str(PDF)], session, history, rows)[-1][-1] == [2,"Direct answer"]
    assert app.reset() == (None, [], [], "")

def test_scoring():
    from evaluate import score
    assert score([], "Hello", None, None) == (True, None)
    assert score(["calculator"], "4", "search_documents", 1) == (False, False)
    assert score(["search_documents"], "[tool-library.pdf, p. 2]", "search_documents", 2) == (True, True)


@pytest.mark.parametrize("page", [1, 99])
def test_granite_citation_spacing(page):
    reply = AIMessage(content=f"Nine days [tool-library.pdf, p.\u202f{page}]")
    model = ScriptedChat(call(query="loan period"), reply)
    answer, _ = ask(build_graph([PDF], model), "Loan period?", "spacing")
    assert answer == ("Nine days [tool-library.pdf, p. 1]" if page == 1 else NO_MATCH)
