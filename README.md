# RAG Chatbot

Chat with any PDF, knowledge base, or dataset using **semantic search + LLM**.

Upload your documents, and the app chunks, embeds, and indexes them with FAISS.
Ask questions in a chat interface and get grounded answers with source references.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- **100% free** — Groq API (free tier) + local HuggingFace embeddings, no paid API needed
- **Multi-format upload** — PDF, TXT, CSV, Markdown
- **Semantic search** — FAISS vector store with local sentence-transformer embeddings
- **Conversational** — Chat history with context-aware follow-ups
- **Configurable** — Chunk size, overlap, top-K, and model selection (Llama 3.3, Mixtral, Gemma 2)
- **Source transparency** — View retrieved chunks and file sources for every answer

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/diaboliquepapillon/rag-chatbot.git
cd rag-chatbot

# 2. Create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

Get a **free Groq API key** at [console.groq.com](https://console.groq.com/keys), enter it in the sidebar, upload documents, and start chatting.

## How It Works

```
Documents ──► Chunk & Clean ──► Embed (OpenAI) ──► FAISS Index
                                                        │
User Question ──► Embed Query ──► Similarity Search ────┤
                                                        ▼
                                              Top-K Chunks + Chat History
                                                        │
                                                        ▼
                                                LLM Generates Answer
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (free, local) |
| Vector Store | FAISS |
| LLM | Groq — Llama 3.3 70B / Mixtral / Gemma 2 (free tier) |
| Document Loaders | LangChain (PDF, CSV, TXT) |

## License

MIT
