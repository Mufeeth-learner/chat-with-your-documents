"""Chat With Your Documents - RAG app (Streamlit + ChromaDB + Groq)."""
import os

import streamlit as st
from groq import (APIConnectionError, AuthenticationError, Groq,
                  RateLimitError)

import rag

st.set_page_config(page_title="Chat With Your Documents", page_icon="📄")


def get_api_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


@st.cache_resource
def collection():
    return rag.get_collection()


st.session_state.setdefault("messages", [])

with st.sidebar:
    st.header("1. Add documents")
    files = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"],
                             accept_multiple_files=True)
    size = st.slider("Chunk size (characters)", 300, 1500, 800, 100)
    overlap = st.slider("Chunk overlap", 0, 300, 150, 25)
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 8, 4)

    if st.button("Process documents", disabled=not files):
        with st.spinner("Chunking and embedding..."):
            total = sum(rag.add_document(collection(), f.name, f.read(),
                                         size, overlap) for f in files)
        st.success(f"Stored {total} chunks in the vector database.")
    st.caption(f"Chunks in database: {collection().count()}")

    if st.button("Clear database & chat"):
        rag.clear_collection()
        st.cache_resource.clear()
        st.session_state.messages = []
        st.rerun()

st.title("📄 Chat With Your Documents")
st.caption("Document → Chunking → Embeddings → Vector DB → Retrieval → LLM → Answer")

api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY is not set. See the README.")
    st.stop()
client = Groq(api_key=api_key)

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources used"):
                for i, c in enumerate(m["sources"], 1):
                    st.markdown(f"**[{i}] {c['source']} ({c['page']})** "
                                f"- similarity {c['score']}")
                    st.caption(c["text"])

question = st.chat_input("Ask a question about your documents...")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if collection().count() == 0:
            st.warning("Upload and process a document first.")
            st.stop()
        try:
            with st.spinner("Searching documents..."):
                chunks = rag.retrieve(collection(), question, top_k)
                history = [{"role": m["role"], "content": m["content"]}
                           for m in st.session_state.messages]
                reply = rag.answer(client, question, chunks, history)
            st.session_state.messages.append(
                {"role": "user", "content": question})
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "sources": chunks})
            st.rerun()
        except AuthenticationError:
            st.error("Invalid API key.")
        except RateLimitError:
            st.error("Rate limit reached. Try again shortly.")
        except APIConnectionError:
            st.error("Network problem. Please retry.")
