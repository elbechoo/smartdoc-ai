"""
SmartDoc — AI Document Q&A Assistant
Author: Hachem Zenati
Tools: Python, Streamlit, Claude API, PyPDF2, LangChain-style chunking
"""

import streamlit as st
import anthropic
import PyPDF2
import io
import re
from pathlib import Path

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="SmartDoc — AI Document Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background-color: #0d1117; }
  .stApp { background-color: #0d1117; color: #e6edf3; }
  .block-container { padding-top: 2rem; }
  .chat-message-user {
    background: #1f2937; border-radius: 10px;
    padding: 12px 16px; margin: 8px 0;
    border-left: 3px solid #58a6ff;
  }
  .chat-message-ai {
    background: #161b22; border-radius: 10px;
    padding: 12px 16px; margin: 8px 0;
    border-left: 3px solid #26a641;
  }
  .stat-card {
    background: #161b22; border-radius: 8px;
    padding: 12px; border: 1px solid #30363d;
    text-align: center;
  }
  .stat-value { font-size: 1.4rem; font-weight: bold; color: #58a6ff; }
  .stat-label { font-size: 0.75rem; color: #8b949e; margin-top: 2px; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def extract_text_from_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")

def chunk_text(text: str, chunk_size: int = 3000, overlap: int = 300) -> list[str]:
    """Split text into overlapping chunks for better context retrieval."""
    words  = text.split()
    chunks = []
    step   = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def find_relevant_chunks(query: str, chunks: list[str], top_k: int = 4) -> list[str]:
    """Simple keyword-based retrieval (no embeddings needed)."""
    query_words = set(re.sub(r'[^\w\s]', '', query.lower()).split())
    scores = []
    for chunk in chunks:
        chunk_words = set(re.sub(r'[^\w\s]', '', chunk.lower()).split())
        score = len(query_words & chunk_words)
        scores.append(score)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [chunks[i] for i in top_indices if scores[i] > 0] or chunks[:top_k]

def ask_claude(question: str, context_chunks: list[str], history: list) -> str:
    """Send question + relevant context to Claude API."""
    client = anthropic.Anthropic()
    context = "\n\n---\n\n".join(context_chunks)
    system_prompt = f"""You are SmartDoc, an expert document analyst.
You have been given excerpts from a document uploaded by the user.
Answer questions accurately based ONLY on the document content provided.
If the answer is not in the document, say so clearly.
Be concise, structured, and highlight key numbers or facts when relevant.

DOCUMENT EXCERPTS:
{context}"""

    messages = []
    for turn in history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": question})

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        system=system_prompt,
        messages=messages
    )
    return response.content[0].text

# ── Session state ─────────────────────────────────────────────
if "chunks"       not in st.session_state: st.session_state.chunks       = []
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "doc_name"     not in st.session_state: st.session_state.doc_name     = None
if "doc_stats"    not in st.session_state: st.session_state.doc_stats    = {}

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 SmartDoc")
    st.markdown("*AI-powered document Q&A*")
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "txt"],
        help="Supports PDF and TXT files"
    )

    if uploaded_file:
        with st.spinner("Processing document..."):
            file_bytes = uploaded_file.read()
            if uploaded_file.name.endswith(".pdf"):
                raw_text = extract_text_from_pdf(file_bytes)
            else:
                raw_text = extract_text_from_txt(file_bytes)

            chunks = chunk_text(raw_text)
            st.session_state.chunks    = chunks
            st.session_state.doc_name  = uploaded_file.name
            st.session_state.doc_stats = {
                "chars":    len(raw_text),
                "words":    len(raw_text.split()),
                "chunks":   len(chunks),
                "pages_est":max(1, len(raw_text) // 2000),
            }
            st.session_state.chat_history = []

        st.success(f"✅ Ready: **{uploaded_file.name}**")

    if st.session_state.doc_stats:
        st.divider()
        st.markdown("**Document Stats**")
        s = st.session_state.doc_stats
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f'<div class="stat-card"><div class="stat-value">{s["words"]:,}</div><div class="stat-label">Words</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="stat-card"><div class="stat-value">{s["chunks"]}</div><div class="stat-label">Chunks</div></div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("**Try asking:**")
    example_qs = [
        "Summarize this document",
        "What are the key findings?",
        "List all numbers/metrics mentioned",
        "What is the main conclusion?",
    ]
    for q in example_qs:
        if st.button(q, use_container_width=True, key=q):
            st.session_state["prefill_q"] = q

    if st.session_state.chat_history:
        st.divider()
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

# ── Main area ─────────────────────────────────────────────────
st.markdown("# 📄 SmartDoc — AI Document Q&A")
st.markdown("Upload a PDF or TXT document, then ask anything about it.")
st.divider()

if not st.session_state.chunks:
    st.info("👈 Upload a document from the sidebar to get started.")
    st.markdown("""
    **What SmartDoc can do:**
    - 📊 Extract key metrics and KPIs from reports
    - 📝 Summarize long documents in seconds
    - 🔍 Answer specific questions from the content
    - 📋 List findings, conclusions, or action items
    - 💬 Multi-turn conversation with memory
    """)
else:
    # Chat history display
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-message-user">🧑 <strong>You:</strong><br>{msg["content"]}</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-message-ai">🤖 <strong>SmartDoc:</strong><br>{msg["content"]}</div>',
                        unsafe_allow_html=True)

    # Input
    prefill = st.session_state.pop("prefill_q", "")
    question = st.chat_input(
        placeholder=f"Ask anything about '{st.session_state.doc_name}'...",
    ) or prefill

    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.spinner("Thinking..."):
            relevant = find_relevant_chunks(question, st.session_state.chunks)
            answer   = ask_claude(question, relevant, st.session_state.chat_history[:-1])
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

# ── CSV Export ────────────────────────────────────────────────
import csv, io as _io

def export_qa_csv(history):
    """Export Q&A conversation as CSV audit log."""
    output = _io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['#', 'Role', 'Message'])
    for i, msg in enumerate(history, 1):
        writer.writerow([i, msg['role'].capitalize(), msg['content']])
    return output.getvalue()

# Inject export button into sidebar when there's history
with st.sidebar:
    if st.session_state.chat_history:
        st.divider()
        csv_data = export_qa_csv(st.session_state.chat_history)
        st.download_button(
            label="📥 Export Q&A as CSV",
            data=csv_data,
            file_name="smartdoc_qa_log.csv",
            mime="text/csv",
            use_container_width=True,
        )
