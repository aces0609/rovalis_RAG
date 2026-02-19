# Rovali's Menu RAG

A small **Retrieval-Augmented Generation (RAG)** app that answers questions using the Rovali's Ristorante Italiano in-house menu PDF.

## What it does

- Loads the menu from `In-House Menu _ Rovali's Ristorante Italiano.pdf`
- Chunks and embeds the text with **sentence-transformers** (runs locally, no API key for retrieval)
- Stores embeddings in **ChromaDB** (persisted in `./chroma_menu`)
- For each question: retrieves relevant menu excerpts, then either:
  - **With Ollama (local):** if `OLLAMA_MODEL` is set, uses your local Ollama model (no API key).
  - **With OpenAI:** if `OPENAI_API_KEY` is set, uses GPT for a natural-language answer.
  - **Without either:** returns the retrieved excerpts as the answer.

## Setup

1. **Python 3.10+** recommended.

2. **Create a virtual environment** (recommended, so dependencies stay isolated):

   ```bash
   python -m venv venv
   ```

3. **Activate the venv**, then install the project requirements:

   Activate (pick one for your OS):

   - **Windows (PowerShell):** `venv\Scripts\Activate.ps1`  
   - **Windows (Command Prompt):** `venv\Scripts\activate.bat`  
   - **macOS / Linux:** `source venv/bin/activate`  

   Your prompt should show `(venv)` when it’s active. Then install from `requirements.txt`:

   ```bash
   pip install -r requirements.txt
   ```

   This installs the RAG dependencies (pypdf, sentence-transformers, chromadb, openai, python-dotenv) into the venv. The first time you run the app, it will also download the embedding model (~80MB) and build the Chroma index from the PDF.

   **Quick one-liner (Windows PowerShell)** — create venv, activate, and install in one go:
   ```powershell
   python -m venv venv; .\venv\Scripts\Activate.ps1; pip install -r requirements.txt
   ```

   **Without activating** — you can still install into the venv by calling its `pip` directly:
   - **Windows:** `venv\Scripts\pip.exe install -r requirements.txt`
   - **macOS / Linux:** `venv/bin/pip install -r requirements.txt`

4. **Optional — natural-language answers:**

   - **Local (recommended):** See **[OLLAMA_SETUP.md](OLLAMA_SETUP.md)** for full steps. In short: install [Ollama](https://ollama.com), run `ollama pull llama3.2`, then in `.env` set `OLLAMA_MODEL=llama3.2`. Optional: `OLLAMA_BASE_URL=http://localhost:11434/v1` if Ollama runs elsewhere.

   - **Or use OpenAI:** Set `OPENAI_API_KEY=sk-...` in `.env`.

   If you skip both, the app still works and will return the relevant menu snippets.

## Usage

**Example notebook (Jupyter):**

Open `example.ipynb` to run retrieval and RAG steps interactively.

**One-off question (command line):**

```bash
python rag.py What gluten free options are there?
python rag.py How much is the Tour of Rovali's?
```

**Interactive Q&A:**

```bash
python rag.py
```

Then type your questions and press Enter. Type `quit` or press Ctrl+C to exit.

## Example questions

- What pasta dishes do you have?
- How much is the Fettuccini Alfredo?
- What comes with the Bacci roll?
- Do you have gluten free options?
- What's on the kid's menu?
- What are the pizza sizes and prices?

## Project layout

- `rag.py` — PDF loading, chunking, embeddings, ChromaDB, retrieval, and optional LLM answer.
- `requirements.txt` — Python dependencies.
- `venv/` — Virtual environment (create with `python -m venv venv`; ignored by git).
- `chroma_menu/` — Created on first run; persisted vector store (you can delete it to rebuild from the PDF).
- `In-House Menu _ Rovali's Ristorante Italiano.pdf` — Source menu (keep in this folder).

## Rebuilding the index

Delete the `chroma_menu` folder and run the app again; the index will be rebuilt from the PDF.
