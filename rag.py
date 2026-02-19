"""
RAG system for Rovali's Ristorante Italiano menu.
Loads the menu PDF, chunks it, embeds with sentence-transformers, and answers questions.
"""

import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Lazy imports for heavy deps
_pdf_reader = None
_embedding_model = None
_chroma_client = None
_collection = None


def get_pdf_text(pdf_path: str) -> str:
    """Extract text from the menu PDF."""
    from pypdf import PdfReader

    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"Menu PDF not found: {pdf_path}")
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def clean_and_chunk(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Clean menu text and split into overlapping chunks for retrieval."""
    # Normalize whitespace, drop page markers
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"-- \d+ of \d+ --", "", text)
    text = re.sub(r"^\s+|\s+$", "", text)

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            # Try to break at a sentence or line end
            break_at = text.rfind(".", start, end + 1)
            if break_at == -1:
                break_at = text.rfind(" ", start, end + 1)
            if break_at != -1 and break_at > start:
                end = break_at + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end < len(text) else len(text)
    return chunks


def get_embedding_model():
    """Lazy-load sentence-transformers model."""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def get_collection(persist_dir: str = "./chroma_menu", pdf_path: str | None = None, rebuild: bool = False):
    """Get or build Chroma collection for the menu."""
    global _chroma_client, _collection

    import chromadb
    from chromadb.config import Settings

    pdf_path = pdf_path or str(Path(__file__).parent / "In-House Menu _ Rovali's Ristorante Italiano.pdf")

    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))

    coll_name = "rovalis_menu"
    existing = [c.name for c in _chroma_client.list_collections()]

    if rebuild or coll_name not in existing:
        # Build from PDF
        text = get_pdf_text(pdf_path)
        chunks = clean_and_chunk(text)
        if not chunks:
            raise ValueError("No text chunks extracted from menu PDF.")

        model = get_embedding_model()
        embeddings = model.encode(chunks).tolist()

        if coll_name in existing:
            _chroma_client.delete_collection(coll_name)
        _collection = _chroma_client.create_collection(name=coll_name, metadata={"description": "Rovali's menu"})
        _collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            embeddings=embeddings,
            documents=chunks,
        )
        return _collection

    _collection = _collection or _chroma_client.get_collection(coll_name)
    return _collection


def retrieve(query: str, top_k: int = 5, pdf_path: str | None = None) -> list[str]:
    """Retrieve top-k menu chunks relevant to the query."""
    coll = get_collection(pdf_path=pdf_path)
    model = get_embedding_model()
    q_emb = model.encode([query]).tolist()
    results = coll.query(query_embeddings=q_emb, n_results=top_k)
    docs = results["documents"][0] if results["documents"] else []
    return docs


def _get_llm_client():
    """Return (OpenAI client, model name) for Ollama or OpenAI, or (None, None)."""
    try:
        from openai import OpenAI
    except ImportError:
        return None, None

    ollama_model = os.environ.get("OLLAMA_MODEL", "").strip()
    if ollama_model:
        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").strip()
        return OpenAI(base_url=base, api_key="ollama"), ollama_model

    if os.environ.get("OPENAI_API_KEY"):
        return OpenAI(), "gpt-4o-mini"
    return None, None


def answer_with_llm(query: str, retrieved_chunks: list[str]) -> str:
    """Generate an answer using Ollama (local) or OpenAI from retrieved menu chunks."""
    client, model = _get_llm_client()
    if client is None:
        return format_fallback_answer(query, retrieved_chunks)

    context = "\n\n---\n\n".join(retrieved_chunks)
    system = (
        "You are a helpful assistant for Rovali's Ristorante Italiano. "
        "Answer only using the provided menu excerpts. Be concise. "
        "If the menu doesn't contain the answer, say so and suggest asking staff."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Menu excerpts:\n\n{context}\n\nQuestion: {query}"},
            ],
            max_tokens=400,
        )
        content = response.choices[0].message.content
        return content.strip() if content else format_fallback_answer(query, retrieved_chunks)
    except Exception as e:
        return f"[LLM error: {e}]\n\n" + format_fallback_answer(query, retrieved_chunks)


def format_fallback_answer(query: str, chunks: list[str]) -> str:
    """When no LLM is configured, return a concise summary of retrieved chunks."""
    if not chunks:
        return "No relevant menu information found. Try asking about dishes, prices, or categories (e.g. pasta, salads, pizza)."
    intro = "From the menu:\n\n"
    return intro + "\n\n".join(chunks[:3])


def ask(query: str, top_k: int = 5, use_llm: bool = True, pdf_path: str | None = None) -> str:
    """Answer a question about the menu using RAG."""
    chunks = retrieve(query, top_k=top_k, pdf_path=pdf_path)
    if use_llm and _get_llm_client()[0] is not None:
        return answer_with_llm(query, chunks)
    return format_fallback_answer(query, chunks)


if __name__ == "__main__":
    import sys

    pdf_path = None
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        print("Question:", q)
        print("\nAnswer:")
        print(ask(q, pdf_path=pdf_path))
    else:
        print("Rovali's Menu RAG — ask anything about the menu. (Ctrl+C or 'quit' to exit.)\n")
        while True:
            try:
                q = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in ("quit", "exit", "q"):
                break
            print("\nAnswer:")
            print(ask(q, pdf_path=pdf_path))
            print()
