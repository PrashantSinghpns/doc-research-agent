"""Check Phase 0 locally without reading keys or calling IBM."""
import os
import sys
from importlib.metadata import version
from pathlib import Path

if sys.version_info[:2] != (3, 11):
    raise SystemExit("Activate the Python 3.11 environment first.")

pins = Path(__file__).with_name("requirements.txt").read_text().splitlines()
for pin in pins:
    package, expected = pin.split("==")
    installed = version(package)
    if installed != expected:
        raise SystemExit(f"{package}: expected {expected}, found {installed}")

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio
import pytest
from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_ibm import ChatWatsonx
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

print(f"PASS: Python 3.11, {len(pins)} pinned packages and imports.")
print("No IBM API call made.")
