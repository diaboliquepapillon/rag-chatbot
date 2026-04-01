import streamlit as st
import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(1200px 500px at 10% -10%, #eef2ff 0%, #ffffff 40%) fixed;
    }

    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.65);
        backdrop-filter: blur(8px);
    }

    /* Main header */
    .main-header {
        background: linear-gradient(100deg, #4f46e5 0%, #7c3aed 52%, #db2777 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.25rem;
        font-weight: 900;
        margin-bottom: 0;
        letter-spacing: -0.4px;
    }
    .sub-header {
        color: #5b6475;
        font-size: 1.05rem;
        margin-top: -6px;
        margin-bottom: 12px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8faff 0%, #eef2ff 100%);
        border-right: 1px solid #e5e7eb;
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #4a4e69;
    }

    /* Chat bubbles */
    .stChatMessage[data-testid="stChatMessage"] {
        border-radius: 14px;
        border: 1px solid #eceff5;
        box-shadow: 0 3px 14px rgba(15, 23, 42, 0.04);
    }

    /* Top stats cards */
    .stat-card {
        border: 1px solid #e8eaf3;
        border-radius: 14px;
        padding: 12px 14px;
        background: rgba(255, 255, 255, 0.84);
        min-height: 68px;
    }
    .stat-label {
        color: #6b7280;
        font-size: 0.8rem;
        margin-bottom: 2px;
    }
    .stat-value {
        color: #111827;
        font-weight: 800;
        font-size: 1.2rem;
    }
    .hero-chip {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        border: 1px solid #ddd6fe;
        color: #5b21b6;
        background: #f5f3ff;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 10px;
    }

    /* Status badges */
    .status-ready {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        background: #d4edda;
        color: #155724;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-waiting {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        background: #fef3c7;
        color: #92400e;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state defaults ───────────────────────────────────────────────────

DEFAULTS = {
    "vectorstore": None,
    "chat_history": [],
    "documents_loaded": False,
    "doc_count": 0,
    "chunk_count": 0,
}
for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Helper functions ─────────────────────────────────────────────────────────


def load_and_chunk(files, chunk_size, chunk_overlap):
    """Load uploaded files and split into chunks."""
    all_docs = []
    for f in files:
        suffix = Path(f.name).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name

        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(tmp_path)
            elif suffix == ".csv":
                loader = CSVLoader(tmp_path)
            elif suffix in (".txt", ".md"):
                loader = TextLoader(tmp_path)
            else:
                st.warning(f"Skipping unsupported file: {f.name}")
                continue
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = f.name
                doc.page_content = doc.page_content.replace("\t", " ")
            all_docs.extend(docs)
        finally:
            os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_documents(all_docs)
    return all_docs, chunks


@st.cache_resource
def get_embeddings():
    """Load HuggingFace embeddings (free, runs locally)."""
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def build_vectorstore(chunks):
    """Create a FAISS vectorstore from document chunks."""
    return FAISS.from_documents(chunks, get_embeddings())


SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions based strictly on the \
provided context. If the context does not contain enough information to \
answer, say so honestly. Keep answers concise but complete.

Context:
{context}
"""


def ask(question: str, vectorstore, api_key: str, model: str, top_k: int):
    """Retrieve context and generate an answer."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    relevant_docs = retriever.invoke(question)
    context = "\n\n---\n\n".join(doc.page_content for doc in relevant_docs)
    sources = list({doc.metadata.get("source", "unknown") for doc in relevant_docs})

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])

    llm = ChatGroq(model=model, temperature=0.2, api_key=api_key)
    chain = prompt | llm

    history_msgs = []
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            history_msgs.append(HumanMessage(content=msg["content"]))
        else:
            history_msgs.append(AIMessage(content=msg["content"]))

    response = chain.invoke({
        "context": context,
        "history": history_msgs[-10:],  # keep last 5 turns
        "question": question,
    })

    return response.content, sources, relevant_docs


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Settings")
    default_key = os.environ.get("GROQ_API_KEY", "")
    if default_key:
        api_key = default_key
        st.success("API key loaded")
    else:
        api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
        st.caption("[Get a free key at console.groq.com](https://console.groq.com/keys)")
    model = st.selectbox("Model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"])

    st.divider()
    st.markdown("### Chunking")
    chunk_size = st.slider("Chunk size", 200, 2000, 1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, step=50)
    top_k = st.slider("Top-K results", 1, 10, 3)

    st.divider()
    st.markdown("### Upload Documents")
    uploaded = st.file_uploader(
        "PDF, TXT, CSV, or Markdown",
        type=["pdf", "txt", "csv", "md"],
        accept_multiple_files=True,
    )

    process_btn = st.button("Process Documents", type="primary", use_container_width=True)

    if process_btn:
        if not uploaded:
            st.error("Upload at least one document.")
        else:
            with st.spinner("Loading & chunking documents..."):
                docs, chunks = load_and_chunk(uploaded, chunk_size, chunk_overlap)
            with st.spinner("Building vector index (first run downloads a small model)..."):
                st.session_state.vectorstore = build_vectorstore(chunks)
            st.session_state.documents_loaded = True
            st.session_state.doc_count = len(docs)
            st.session_state.chunk_count = len(chunks)
            st.session_state.chat_history = []
            st.success(f"Indexed **{len(chunks)}** chunks from **{len(uploaded)}** file(s).")

    st.divider()
    if st.session_state.documents_loaded:
        st.markdown(
            f'<span class="status-ready">Ready — {st.session_state.chunk_count} chunks</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-waiting">Waiting for documents</span>',
            unsafe_allow_html=True,
        )

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# ── Main area ────────────────────────────────────────────────────────────────

st.markdown('<p class="main-header">RAG Chatbot</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Chat with your PDFs, knowledge bases, and datasets using semantic search + LLM</p>',
    unsafe_allow_html=True,
)
st.markdown('<span class="hero-chip">Powered by Groq + FAISS + Local Embeddings</span>', unsafe_allow_html=True)

stats_col1, stats_col2, stats_col3 = st.columns(3)
with stats_col1:
    st.markdown(
        f'<div class="stat-card"><div class="stat-label">Status</div><div class="stat-value">{"Ready" if st.session_state.documents_loaded else "Waiting"}</div></div>',
        unsafe_allow_html=True,
    )
with stats_col2:
    st.markdown(
        f'<div class="stat-card"><div class="stat-label">Documents</div><div class="stat-value">{st.session_state.doc_count}</div></div>',
        unsafe_allow_html=True,
    )
with stats_col3:
    st.markdown(
        f'<div class="stat-card"><div class="stat-label">Indexed chunks</div><div class="stat-value">{st.session_state.chunk_count}</div></div>',
        unsafe_allow_html=True,
    )

if not st.session_state.documents_loaded:
    st.info("Upload documents in the sidebar and click **Process Documents** to get started.")

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources"):
                st.write(", ".join(msg["sources"]))

if prompt := st.chat_input("Ask a question about your documents..."):
    if not api_key:
        st.error("Enter your Groq API key in the sidebar.")
    elif not st.session_state.documents_loaded:
        st.warning("Process your documents first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching & generating..."):
                answer, sources, docs = ask(
                    prompt,
                    st.session_state.vectorstore,
                    api_key,
                    model,
                    top_k,
                )
            st.markdown(answer)
            with st.expander("Sources"):
                for src in sources:
                    st.markdown(f"- `{src}`")
            with st.expander("Retrieved chunks"):
                for i, doc in enumerate(docs, 1):
                    st.markdown(f"**Chunk {i}** — *{doc.metadata.get('source', '')}*")
                    st.caption(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))
                    st.divider()

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
