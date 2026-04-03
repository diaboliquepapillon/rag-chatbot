# RAG chatbot

A Streamlit web application that lets users upload documents and query them through a conversational interface using retrieval-augmented generation (RAG). Documents are chunked, embedded locally with a sentence-transformer model, stored in a FAISS vector index, and retrieved at query time to ground responses from a Groq-hosted LLM — keeping the entire pipeline free to run.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## RAG architecture

```
Uploaded files (PDF / TXT / CSV / MD)
        │
        ▼
LangChain document loaders (PyPDFLoader, TextLoader, CSVLoader)
        │
        ▼
RecursiveCharacterTextSplitter
  chunk_size: 200–2000 chars (default 1000)
  chunk_overlap: 0–500 chars (default 200)
        │
        ▼
HuggingFace sentence-transformer  ←  all-MiniLM-L6-v2  (runs locally)
        │
        ▼
FAISS in-memory vector store
        │
User question ──► embed with same model ──► similarity search (top-K, default 3)
        │
        ▼
Top-K chunks joined with "---" separators  +  last 5 conversation turns
        │
        ▼
ChatGroq  (Llama 3.3 70B / Llama 3.1 8B / Mixtral 8×7B / Gemma 2 9B)
temperature = 0.2
system prompt: answer strictly from provided context; admit when context is insufficient
        │
        ▼
Answer  +  source file names  +  raw retrieved chunks (shown in expandable UI)
```

**Chunking.** `RecursiveCharacterTextSplitter` splits on natural boundaries (paragraphs, sentences, whitespace) in descending order until chunks fit the configured character limit. Tabs in loaded text are normalised to spaces before splitting. Each chunk retains its source filename in metadata.

**Embedding.** `all-MiniLM-L6-v2` (via `sentence-transformers`) is loaded once with `@st.cache_resource` and runs entirely on the local machine — no embedding API call is made.

**Retrieval.** FAISS performs an exact L2 / cosine nearest-neighbour search over the chunk embeddings. The number of results returned (top-K) is configurable from 1 to 10 in the sidebar.

**Generation.** Retrieved chunks are concatenated and injected into a system prompt alongside the rolling chat history (capped at the last 10 messages, i.e. 5 turns). The prompt template is built with `ChatPromptTemplate` and a `MessagesPlaceholder` so prior `HumanMessage` / `AIMessage` objects are passed directly to the model, enabling context-aware follow-up questions.

---

## Key techniques and concepts

- **Retrieval-augmented generation (RAG)** — grounding LLM answers in retrieved document context rather than parametric knowledge
- **Recursive character text splitting** — length-based chunking with configurable overlap to preserve context across chunk boundaries
- **Local sentence-transformer embeddings** — `all-MiniLM-L6-v2` for free, offline vector representations
- **FAISS vector store** — in-memory approximate nearest-neighbour index for fast similarity search
- **Conversational memory** — sliding window of the last 5 exchange turns appended to every prompt
- **Source attribution** — retrieved source filenames and raw chunk content surfaced in the UI for every response
- **Multi-format document loading** — PDF (PyPDFLoader), plain text and Markdown (TextLoader), CSV (CSVLoader)
- **Configurable retrieval parameters** — chunk size, chunk overlap, and top-K exposed as sidebar controls

---

## Tech stack

| Component | Library / service |
|---|---|
| UI | Streamlit >= 1.40 |
| Embeddings | `sentence-transformers` >= 3.0 — `all-MiniLM-L6-v2`, runs locally |
| Vector store | `faiss-cpu` >= 1.9 |
| LLM | Groq API via `langchain-groq` >= 0.3 |
| Available models | `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `mixtral-8x7b-32768`, `gemma2-9b-it` |
| Document loaders | `langchain-community` >= 0.3 (PyPDFLoader, TextLoader, CSVLoader) |
| Text splitting | `langchain-text-splitters` >= 0.3 |
| Prompt / chain | `langchain-core` >= 0.3 |
| PDF parsing | `pypdf` >= 5.0 |
| Environment config | `python-dotenv` >= 1.0 |

---

## Installation and usage

### Prerequisites

- Python 3.10 or later
- A free Groq API key from [console.groq.com/keys](https://console.groq.com/keys)

### Setup

```bash
# Clone the repository
git clone https://github.com/diaboliquepapillon/rag-chatbot.git
cd rag-chatbot

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration (optional)

Create a `.env` file in the project root to avoid entering the API key in the UI on every run:

```
GROQ_API_KEY=gsk_...
```

### Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. From there:

1. Enter your Groq API key in the sidebar (skipped if set in `.env`).
2. Adjust chunk size, chunk overlap, and top-K if desired.
3. Upload one or more PDF, TXT, CSV, or Markdown files.
4. Click **Process documents** — the sidebar shows how many chunks were indexed.
5. Type questions in the chat input; each answer includes an expandable source list and the raw retrieved chunks.

---

## Project structure

```
rag-chatbot/
├── app.py              # Entire application — loaders, chunking, embedding,
│                       # FAISS index, Groq chain, and Streamlit UI
├── requirements.txt    # Python dependencies
├── .gitignore          # Excludes .env, .venv, *.faiss, *.pkl, __pycache__
└── README.md
```

---

## Notable outputs and behaviour

- The first run downloads `all-MiniLM-L6-v2` (~90 MB) to the local sentence-transformers cache; subsequent runs reuse it via `@st.cache_resource`.
- The FAISS index is held in memory for the duration of the session and is rebuilt whenever new documents are processed or the page is reloaded.
- Each assistant message in the UI exposes two collapsible sections: the source filenames and the first 500 characters of each retrieved chunk, making retrieval quality directly inspectable.
- Chat history is cleared automatically when documents are reprocessed to avoid mixing context from different knowledge bases.
