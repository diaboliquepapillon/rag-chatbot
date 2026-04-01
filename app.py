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
        background: #f5f7fb;
    }

    [data-testid="stHeader"] {
        background: rgba(245, 247, 251, 0.8);
        backdrop-filter: blur(6px);
    }

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e8ebf2;
    }

    .brand {
        font-size: 1.05rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }
    .brand-sub {
        color: #6b7280;
        font-size: 0.78rem;
        margin-bottom: 1rem;
    }
    .sidebar-group-title {
        color: #9ca3af;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 0.4rem;
    }
    .menu-item {
        border: 1px solid #edf0f6;
        border-radius: 10px;
        padding: 8px 10px;
        color: #1f2937;
        background: #fff;
        margin-bottom: 0.4rem;
        font-size: 0.9rem;
    }
    .menu-item.active {
        background: #eef2ff;
        border-color: #c7d2fe;
        font-weight: 600;
    }
    .session-card {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 10px;
        background: #fbfcff;
        margin-bottom: 0.8rem;
    }

    .main-header {
        color: #0f172a;
        font-size: 2.7rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.4rem;
    }
    .sub-header {
        color: #475569;
        font-size: 1.05rem;
        text-align: center;
        margin-bottom: 1.4rem;
    }
    .hero-icon {
        width: 54px;
        height: 54px;
        margin: 0 auto 0.8rem auto;
        border-radius: 14px;
        background: linear-gradient(140deg, #0f172a 0%, #1e293b 70%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #34d399;
        font-size: 1.2rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.18);
    }
    .center-wrap {
        max-width: 980px;
        margin: 0 auto;
    }

    .prompt-card {
        border: 1px solid #e8ecf4;
        border-radius: 14px;
        padding: 14px;
        background: #fff;
        min-height: 114px;
    }
    .prompt-title {
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.35rem;
    }
    .prompt-text {
        color: #475569;
        font-size: 0.9rem;
    }
    .main-card {
        border: 1px solid #e8ecf4;
        border-radius: 14px;
        background: #fff;
        padding: 12px;
        margin-top: 1rem;
    }
    .stChatMessage[data-testid="stChatMessage"] {
        border-radius: 14px;
        border: 1px solid #e8ecf4;
        background: #fff;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .status-ready {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        background: #dcfce7;
        color: #166534;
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
    st.markdown('<div class="brand">Editorial Intelligence</div><div class="brand-sub">v2.4 READY</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-group-title">MAIN CONSOLE</div>', unsafe_allow_html=True)
    st.markdown('<div class="menu-item active">💬 Current Chat</div><div class="menu-item">🕘 History</div><div class="menu-item">🧩 Templates</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-group-title">ACTIVE SESSION</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="session-card">📄 <strong>{st.session_state.doc_count if st.session_state.doc_count else 0} document(s)</strong><br/><small>{"Indexed" if st.session_state.documents_loaded else "Not indexed yet"}</small></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Model Config")
    default_key = os.environ.get("GROQ_API_KEY", "")
    if default_key:
        api_key = default_key
        st.success("API key loaded")
    else:
        api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
        st.caption("[Get a free key at console.groq.com](https://console.groq.com/keys)")
    model = st.selectbox("Groq hosted model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"])
    st.caption("These models run on Groq infrastructure.")

    st.divider()
    st.markdown("### Knowledge Base")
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

st.markdown('<div class="center-wrap">', unsafe_allow_html=True)
st.markdown('<div class="hero-icon">✦</div>', unsafe_allow_html=True)
st.markdown('<p class="main-header">How can I help?</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Your knowledge base is indexed and ready. Start a conversation or select a curated prompt below.</p>',
    unsafe_allow_html=True,
)

card_col1, card_col2 = st.columns(2)
with card_col1:
    st.markdown('<div class="prompt-card"><div class="prompt-title">Summarize Strategy</div><div class="prompt-text">Extract key points and major decisions from the uploaded document.</div></div>', unsafe_allow_html=True)
with card_col2:
    st.markdown('<div class="prompt-card"><div class="prompt-title">Risk Assessment</div><div class="prompt-text">Identify potential bottlenecks and weak spots in the current plan.</div></div>', unsafe_allow_html=True)
card_col3, card_col4 = st.columns(2)
with card_col3:
    st.markdown('<div class="prompt-card"><div class="prompt-title">Draft Social Copy</div><div class="prompt-text">Generate post ideas based on the strongest insights from the content.</div></div>', unsafe_allow_html=True)
with card_col4:
    st.markdown('<div class="prompt-card"><div class="prompt-title">Creative Brainstorm</div><div class="prompt-text">Ask for alternate angles, hooks, and title ideas from your source docs.</div></div>', unsafe_allow_html=True)

st.markdown('<div class="main-card">', unsafe_allow_html=True)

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

st.markdown('</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)
