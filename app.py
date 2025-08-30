# app/app.py
import streamlit as st
from pathlib import Path
import sys, os
sys.path.append(str(Path(__file__).resolve().parents[1]))

from core.pdf_utils import extract_chunks_from_pdf_bytes
from core.embedder import Embedder
from core.indexer import Retriever
from core.llm_client import call_llm
import numpy as np
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="StudyMate", layout="wide")
ROOT = Path(__file__).parents[1]
DATA_DIR = ROOT / "data"
os.makedirs(DATA_DIR, exist_ok=True)

st.title("📘 StudyMate — AI-Powered PDF Q&A System")
st.markdown("Upload your study materials and ask questions to get AI-powered answers based on your documents.")

# Sidebar
with st.sidebar:
    st.header("Settings")
    chunk_size = st.slider("Chunk size (chars)", 200, 2000, 800, step=100)
    overlap = st.slider("Chunk overlap (chars)", 0, 500, 100, step=50)
    top_k = st.slider("Top-K results", 1, 10, 5)
    max_tokens = st.slider("Max response tokens", 100, 500, 256, step=50)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, step=0.1)
    st.markdown("---")
    st.caption("Add HUGGINGFACE_API_KEY in `.env` to enable IBM Granite LLM responses.")

embedder = Embedder()
retriever = None

# Load existing index if available
if st.button("Load existing index"):
    r = Retriever(dim=embedder.dim())
    ok = r.load()
    if ok:
        retriever = r
        st.success(f"Loaded index with {retriever.index.ntotal} vectors.")
    else:
        st.info("No saved index found in data/")

# File uploader
uploaded = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)

# Build index from uploaded PDFs
if uploaded and st.button("Build index from uploaded PDFs"):
    with st.spinner("Processing PDFs and building index..."):
        all_texts = []
        metadatas = []
        for f in uploaded:
            chunks = extract_chunks_from_pdf_bytes(f.read(), chunk_size=chunk_size, overlap=overlap)
            for i, ch in enumerate(chunks):
                meta = {
                    "source_filename": f.name,
                    "chunk_id": f"{f.name}::p{ch['page']}::{i}",
                    "page": ch["page"],
                    "start": ch["start"],
                    "end": ch["end"],
                    "text": ch["text"]
                }
                all_texts.append(ch["text"])
                metadatas.append(meta)
        if not all_texts:
            st.error("No text extracted.")
        else:
            st.info(f"Embedding {len(all_texts)} chunks...")
            vecs = embedder.embed_texts(all_texts)
            r = Retriever(dim=vecs.shape[1])
            r.build(vecs, metadatas)
            retriever = r
            st.success(f"Built and saved FAISS index with {r.index.ntotal} vectors at data/")

st.markdown("---")

# Question input
query = st.text_input("Ask a question about your documents:")

# Search and answer
if st.button("Search") and query:
    if retriever is None:
        r = Retriever(dim=embedder.dim())
        if r.load():
            retriever = r
        else:
            st.error("No index found. Build index first.")
    
    if retriever:
        with st.spinner("Searching for relevant information..."):
            qvec = embedder.embed_texts([query])
            rows = retriever.search(qvec, top_k=top_k)[0]
            
            if not rows:
                st.warning("No relevant chunks found.")
            else:
                st.subheader("📑 Top retrieved chunks")
                context_texts = []
                for i, item in enumerate(rows):
                    md = item["metadata"]
                    score = item["score"]
                    with st.expander(f"{i+1}. {md.get('source_filename')} (page {md.get('page')}) — score: {score:.4f}"):
                        st.write(md.get("text")[:1000])  # snippet
                    context_texts.append(md.get("text"))
                
                # Build prompt
                prompt = """You are StudyMate, an AI assistant that helps students understand their study materials. 
                Use ONLY the following chunks as context to answer the question. 
                If the answer cannot be found in the chunks, say that you don't have enough information to answer.
                Do not make up information. Cite the source document and page number when possible.
                
                """
                
                for i, t in enumerate(context_texts):
                    prompt += f"[CHUNK_{i+1}]\n{t}\n\n"
                
                prompt += f"Question: {query}\n\nAnswer:"
                
                st.markdown("### 🤖 AI Answer")
                with st.spinner("Generating answer using IBM Granite model via Hugging Face API..."):
                    answer = call_llm(prompt, max_tokens=max_tokens, temperature=temperature)
                    st.write(answer)
