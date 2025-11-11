"""
D&D Storytelling RAG API (FastAPI + Qdrant + LangChain/LangGraph)

Quickstart
----------
1) Run Qdrant locally (Docker):
   docker run -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant

2) (Optional) Start a local LLM via Ollama:
   - Install: https://ollama.ai
   - Pull:   ollama pull llama3.1:8b-instruct-q4_0

3) Install deps:
   pip install fastapi uvicorn qdrant-client langchain langchain-community langgraph datasets sentence-transformers tiktoken pydantic-settings rich
   # optional
   pip install ragas arize-phoenix-client langsmith rank-bm25

4) Set env (one of):
   # Local LLM via Ollama (recommended to start)
   export LLM_PROVIDER=ollama
   export OLLAMA_MODEL=llama3.1:8b-instruct-q4_0

   # OR OpenAI (requires API key)
   export LLM_PROVIDER=openai
   export OPENAI_API_KEY=sk-...
   export OPENAI_MODEL=gpt-4o-mini


5) Launch:
   uvicorn dnd.app:app --reload

Collections
-----------
- dnd-srd:     D&D SRD (rules) chunks
- fairytaleqa: FairytaleQA stories + Q&A
- writeprompts: WritingPrompts prompts (for creative grounding)

Endpoints (high level)
----------------------
- POST /ingest/srd         {"paths": ["/path/to/srd/*.md"], "chunk_chars": 1200}
- POST /ingest/fairytaleqa {"split": "train"}
- POST /ingest/writingprompts {"limit": 5000}
- POST /search {"query": "how do saving throws work?", "k": 8}
- POST /play   {"session_id": "abc", "user": "I attack the goblin with my longsword"}

Notes
-----
- Uses batched embedding + asyncio pipeline for ingestion.
- Retrieval is dense-first with optional BM25 re-rank over candidate payloads.
- LangGraph agent graph: Retrieve -> Draft -> RulesCheck -> Finalize. RulesCheck nudges the model back to RAW/SRD.
- Plug LangSmith/LangSmith tracing via env LANGCHAIN_TRACING_V2=1 & LANGCHAIN_API_KEY.
- For RAGAS/observability hooks, see TODO comments at bottom.
"""
from __future__ import annotations
import os
import glob
import asyncio
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException
from rich import print as rprint

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from dnd.utils.utils import load_pdf_pages, clean_pdf_text, stitch_page_runs, extract_pages_with_headings

from dnd.utils.settings import settings
from dnd.qdrant import qdrant
from dnd.embed import embed_upsert, embedder
from dnd.graph import app_graph
from dnd.api_types import IngestSRDRequest, SearchRequest, PlayRequest


# --- FastAPI ---------------------------------------------------
app = FastAPI(title="D&D Story RAG API", version="0.1.0")

@app.get("/")
def root():
    return {"ok": True, "collections": [c.name for c in qdrant.get_collections().collections]}

# SRD ingest from local text/markdown files
@app.post("/ingest/srd")
async def ingest_srd(req: IngestSRDRequest):
    paths = []
    for p in req.paths:
        paths.extend(glob.glob(p))
    if not paths:
        raise HTTPException(400, "No files matched")

    docs: List[Document] = []
    for fp in paths:
        if fp.endswith(".pdf"):
            # Tuned pdfplumber extraction
            # Prefer heading-aware extraction to preserve structure
            pages_raw = extract_pages_with_headings(fp, size_boost=1.2)
            # Clean each page, then stitch across page boundaries
            cleaned_pages = [clean_pdf_text(p).strip() for p in pages_raw]
            non_empty = [t for t in cleaned_pages if t]
            stitched = stitch_page_runs(non_empty).strip() if non_empty else ""
            n_pages = len(cleaned_pages)
            avg_len = (sum(len(t) for t in non_empty) / max(1, len(non_empty))) if n_pages else 0
            rprint(f"[blue]PDF ingest[/blue] {fp}: pages={n_pages}, avg_len={avg_len:.1f}, stitched_len={len(stitched)}")
            if stitched:
                docs.append(
                    Document(
                        page_content=stitched,
                        metadata={"source": "dnd-srd", "path": fp},
                    )
                )
        else:
            try:
                text = open(fp, "r", encoding="utf-8", errors="ignore").read()
                docs.append(
                    Document(
                        page_content=clean_pdf_text(text),
                        metadata={"source": "dnd-srd", "path": fp},
                    )
                )
            except Exception as e:
                rprint(f"[red]Failed to read {fp}: {e}")

    if not docs:
        raise HTTPException(400, "No docs read")

    csize = req.chunk_chars or settings.chunk_chars
    await embed_upsert("dnd-srd", docs, chunk_size=csize, overlap=settings.chunk_overlap)
    return {"ok": True, "ingested": len(docs)}


# Search endpoint (dense + optional BM25 rerank over results)
@app.post("/search")
async def search(req: SearchRequest):
    vec = (await embedder.aencode([req.query]))[0]
    results: Dict[str, Any] = {}
    for cname in ("dnd-srd"):
        try:
            hits = qdrant.search(collection_name=cname, query_vector=vec, limit=req.k, with_payload=True)
            results[cname] = [
                {"score": float(h.score), "text": h.payload.get("text", ""), "id": h.id}
                for h in hits
            ]
        except Exception as e:
            results[cname] = {"error": str(e)}
    return {"query": req.query, "results": results}

# Play endpoint (LangGraph)
@app.post("/play")
async def play(req: PlayRequest):
    state: PlayState = {"session_id": req.session_id, "query": req.user}
    out = await app_graph.ainvoke(state)
    return {"session_id": req.session_id, "scene": out.get("final", out.get("draft", ""))}

# --- TODOs: Evals & Observability ------------------------------
# 1) Wire LangSmith tracing: set LANGCHAIN_TRACING_V2=1 and LANGCHAIN_API_KEY env.
# 2) Add RAGAS batch runner comparing retrieval contexts vs ground-truth Q&A from FairytaleQA.
# 3) Add Phoenix spans: from arize.phoenix import trace as px; wrap retrieve/draft/rules_check.
# 4) Hybrid search: install SPLADE or use Qdrant sparse vectors; blend scores client-side.
# 5) Fine-tuning: export conversations from /play and run lightweight SFT on small models (e.g., LoRA on 3B/7B) for rules adherence and style.

if __name__ == "__main__":
    req = IngestSRDRequest(paths=["./docs/SRD-OGL_V51_small.pdf"])
    asyncio.run(ingest_srd(req))