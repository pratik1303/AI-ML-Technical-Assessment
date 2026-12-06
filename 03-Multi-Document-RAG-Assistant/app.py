# app.py
import tempfile
from pathlib import Path
import streamlit as st
from preprocessing import extract_pdf_pages, create_chunks
from vector_store import build_index, load_index, build_bm25
from rag_pipeline import answer_question

st.title("Document Q&A")

if "index" not in st.session_state:
    st.session_state.index, st.session_state.chunks = load_index()
    st.session_state.bm25 = build_bm25(st.session_state.chunks)
    st.session_state.messages = []

with st.sidebar:
    st.write("Indexed documents:", sorted({c["source"] for c in st.session_state.chunks}))
    st.write("Chunks:", len(st.session_state.chunks))
    files = st.file_uploader("Upload PDFs (name them like report_fy2024.pdf)", type="pdf", accept_multiple_files=True)
    if st.button("Process uploaded PDFs") and files:
        try:
            with st.spinner("Indexing PDFs..."):
                with tempfile.TemporaryDirectory() as tmp:
                    pages = []
                    for f in files:
                        path = Path(tmp) / f.name
                        path.write_bytes(f.getvalue())
                        pages += extract_pdf_pages(path)
                chunks = create_chunks(pages)
                st.session_state.index = build_index(chunks)
                st.session_state.chunks = chunks
                st.session_state.bm25 = build_bm25(chunks)
                st.session_state.messages = []
            st.rerun()
        except ValueError as e:
            st.error(str(e))
    if st.button("Reset conversation"):
        st.session_state.messages = []
        st.rerun()

def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"].replace("$", r"\$"))
        if message.get("sources"):
            st.caption("Sources: " + ", ".join(f"{s} p.{p}" for s, p in message["sources"]))
        if message.get("results"):
            with st.expander(f'Retrieved passages (search query: {message["query"]})'):
                for r in message["results"]:
                    st.markdown(f'**{r["source"]}, page {r["page"]}** (score {r["score"]:.2f})')
                    st.text(r["text"][:400])

for m in st.session_state.messages:
    show(m)

if question := st.chat_input("Ask a question about the documents"):
    show({"role": "user", "content": question})
    try:
        with st.spinner("Searching the documents..."):
            out = answer_question(question, st.session_state.messages, st.session_state.index,
                                  st.session_state.chunks, st.session_state.bm25)
    except Exception:
        st.error("The AI service is busy or unavailable right now. Please try again in a moment.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        reply = {"role": "assistant", "content": out["answer"], "sources": out["sources"],
                 "query": out["query"], "results": out["results"]}
        st.session_state.messages.append(reply)
        show(reply)