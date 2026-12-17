"""Page-aware retrieval adapted from PrashantSinghpns/rag-document-qa-chatbot."""
import re
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from pypdf import PdfReader
from rank_bm25 import BM25Plus

STOP = set(
    "a an and are as at be by can do does for from how i in is it of on or should "
    "the to what when where which with".split()
)
NO_MATCH = "I couldn't find this in the documents."


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.casefold()) if w not in STOP]


def chunk_page(text: str, source: str, page: int) -> list[Document]:
    words = text.split()
    chunks = []
    for start in range(0, len(words), 140):
        chunks.append(Document(
            page_content=" ".join(words[start:start + 180]),
            metadata={"source": source, "page": page},
        ))
        if start + 180 >= len(words):
            break
    return chunks


def load_pdf(path: Path) -> list[Document]:
    if path.suffix.lower() != ".pdf" or path.stat().st_size > 10 * 1024 * 1024:
        raise ValueError("Choose a PDF of at most 10 MiB.")
    with path.open("rb") as stream:
        reader = PdfReader(stream)
        if reader.is_encrypted or len(reader.pages) > 100:
            raise ValueError("Choose an unencrypted PDF of up to 100 pages.")
        chunks = []
        for number, page in enumerate(reader.pages, start=1):
            chunks.extend(chunk_page(page.extract_text() or "", path.name, number))
    if not chunks:
        raise ValueError("No text found. Scanned PDFs need OCR first.")
    return chunks


def build_index(chunks: list[Document]) -> BM25Retriever | None:
    docs = [doc for doc in chunks if tokens(doc.page_content)]
    if not docs:
        return None
    # BM25Plus keeps matches positive even in a one- or two-page collection.
    corpus = [tokens(doc.page_content) for doc in docs]
    return BM25Retriever(
        docs=docs, vectorizer=BM25Plus(corpus, delta=0, k1=1.2),
        preprocess_func=tokens, k=3,
    )


def search(index: BM25Retriever | None, query: str) -> str:
    terms = set(tokens(query))
    if not index or not terms:
        return NO_MATCH
    hits = []
    for doc in index.invoke(query):
        # A top-k retriever can include zero-scoring passages.
        if terms.intersection(tokens(doc.page_content)):
            meta = doc.metadata
            hits.append(f"[{meta['source']}, p. {meta['page']}] {doc.page_content}")
    return "\n\n".join(hits) or NO_MATCH
