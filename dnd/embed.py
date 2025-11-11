from __future__ import annotations
import json
import uuid
import asyncio
from typing import List, Tuple
from tqdm import tqdm


from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document

from qdrant_client.http import models as qmodels

from dnd.utils.settings import settings
from dnd.qdrant import ensure_collection, qdrant
from rich import print as rprint

# --- Core utilities --------------------------------------------
class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    async def aencode(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self.model.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True).tolist()
        )




# --- Structure-aware chunking ----------------------------------
import re

HEADING_PAT = re.compile(
    r"^(?:[A-Z][\w'\-]+(?:\s+[A-Z][\w'\-]+){0,6}|[A-Z][A-Z\s'\-]{3,})$|(?:\b(?:Traits|Features|Spellcasting|Equipment|Proficiencies|Actions|Feats|Spells)\b)$",
    re.MULTILINE,
)

def split_sections(text: str) -> List[Tuple[str, str]]:
    paras = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
    sections: List[Tuple[str, List[str]]] = []
    current_title = None
    current: List[str] = []
    for p in paras:
        if len(p) <= 120 and HEADING_PAT.search(p):
            if current:
                sections.append((current_title or "", current))
                current = []
            current_title = p
        else:
            current.append(p)
    if current:
        sections.append((current_title or "", current))
        # Concatenate paragraphs per section
    return [(title, "\n\n".join(body)) for title, body in sections]

def sentence_split_keep_delims(text: str) -> List[str]:
    # Split on end-of-sentence punctuation (., !, ?) optionally followed by closing )"']
    # Use a capturing group for the delimiter, then stitch it back to the left piece.
    parts = re.split(r"([\.!?][\)\"'\]]*)\s+(?=[A-Z\(\[\"'])", text)
    if len(parts) <= 1:
        return [text]
    out: List[str] = []
    left = parts[0]
    for i in range(1, len(parts), 2):
        delim = parts[i]
        right = parts[i+1] if i + 1 < len(parts) else ""
        sent = (left + delim).strip()
        if sent:
            out.append(sent)
        left = right
    if left.strip():
        out.append(left.strip())
    return out

def pack_sentences(text: str, chunk_size: int, overlap: int) -> List[str]:
    sents = [s.strip() for s in sentence_split_keep_delims(text) if s.strip()]
    # Fallback: if sentence detection is too sparse, do a char-based windowing
    if len(sents) <= max(2, len(text) // (chunk_size * 2)):
        chunks: List[str] = []
        i = 0
        while i < len(text):
            end = min(len(text), i + chunk_size)
            # try to end at a whitespace
            j = end
            while j > i and j < len(text) and not text[j].isspace():
                j -= 1
            if j <= i:
                j = end
            chunk = text[i:j].strip()
            if chunk:
                chunks.append(chunk)
            i = max(j - overlap, i + 1)
        return chunks
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0
    for s in sents:
        # If a single sentence is longer than chunk_size, split it by clauses/commas and then by chars
        if len(s) > chunk_size:
            # First, split on clause boundaries
            parts = re.split(r"(?<=[,;:\-•])\s+", s)
            for part in parts:
                p = part.strip()
                if not p:
                    continue
                if len(p) > chunk_size:
                    # hard wrap
                    k = 0
                    while k < len(p):
                        sub = p[k:k+chunk_size]
                        if sub:
                            # flush buffer if needed
                            if buf:
                                chunks.append(" ".join(buf))
                                buf, buf_len = [], 0
                            chunks.append(sub)
                        k += chunk_size - overlap if overlap < chunk_size else chunk_size
                    continue
                # try to add this clause to buffer
                if not buf:
                    buf, buf_len = [p], len(p)
                elif buf_len + 1 + len(p) <= chunk_size:
                    buf.append(p); buf_len += 1 + len(p)
                else:
                    chunks.append(" ".join(buf))
                    buf, buf_len = [p], len(p)
            continue
        if not buf:
            buf = [s]
            buf_len = len(s)
            continue
        if buf_len + 1 + len(s) <= chunk_size:
            buf.append(s)
            buf_len += 1 + len(s)
        else:
            chunks.append(" ".join(buf))
            # overlap by last sentences until reaching approx overlap chars
            if overlap > 0:
                kept: List[str] = []
                total = 0
                for prev in reversed(buf):
                    if total + len(prev) + 1 > overlap and kept:
                        break
                    kept.insert(0, prev)
                    total += len(prev) + 1
                buf = kept + [s]
                buf_len = sum(len(x) for x in kept) + (len(kept) - 1 if kept else 0) + (1 if kept else 0) + len(s)
            else:
                buf = [s]
                buf_len = len(s)
    if buf:
        chunks.append(" ".join(buf))
    return chunks

def smart_chunk_text(text: str, chunk_size: int, overlap: int) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    total_len = len(text)
    sections = split_sections(text)
    if not sections:
        for ch in pack_sentences(text, chunk_size, overlap):
            out.append(("", ch))
        # Final guard: if we produced too few chunks, fall back to char windows
        if len(out) < max(3, total_len // (chunk_size * 2)):
            out = [("", c) for c in pack_sentences(text, chunk_size, overlap)]
        return out
    for title, body in sections:
        for ch in pack_sentences(body, chunk_size, overlap):
            out.append((title, ch))
    # Final guard across sections
    if len(out) < max(3, total_len // (chunk_size * 2)):
        out = [("", c) for c in pack_sentences(text, chunk_size, overlap)]
    return out


async def embed_upsert(collection: str, docs: List[Document], batch: int = 256, chunk_size: int | None = None, overlap: int | None = None):
    ensure_collection(collection, embedder.dim)
    # chunk texts
    chunks: List[Document] = []
    for d in docs:
        csize = chunk_size or settings.chunk_chars
        ov = overlap or settings.chunk_overlap
        units = smart_chunk_text(d.page_content, csize, ov)
        avg = (sum(len(u[1]) for u in units) / max(1, len(units))) if units else 0
        rprint(f"[green]chunk[/green] source={d.metadata.get('path', d.metadata.get('source',''))} sections?={(sum(1 for t,_ in units if t))} chunks={len(units)} avg_chars={avg:.1f}")
        for title, c in tqdm(units, desc="build-chunks", leave=False):
            meta = dict(d.metadata or {})
            if title:
                meta["section"] = title
            meta.update({"source": meta.get("source", collection), "meta": json.dumps(meta)})
            chunks.append(Document(page_content=c, metadata=meta))
    rprint(f"[cyan]total chunks[/cyan] {len(chunks)} -> embedding/upserting in batches of {batch}")
    # batch embed & upsert
    async def _process_slice(slice_docs: List[Document]):
        vecs = await embedder.aencode([x.page_content for x in slice_docs], batch_size=settings.emb_batch_size)
        points = []
        for d, v in zip(slice_docs, vecs):
            points.append(qmodels.PointStruct(
                id=str(uuid.uuid4()),
                vector=v,
                payload={"text": d.page_content, **(d.metadata or {})}
            ))
        qdrant.upsert(collection_name=collection, points=points)
        rprint(f"[magenta]upserted[/magenta] {len(points)} points")

    sem = asyncio.Semaphore(settings.max_concurrency)

    async def _bounded(slice_docs):
        async with sem:
            return await _process_slice(slice_docs)

    tasks = []
    for i in range(0, len(chunks), batch):
        tasks.append(asyncio.create_task(_bounded(chunks[i:i+batch])))
    if tasks:
        await asyncio.gather(*tasks)


embedder = Embedder(settings.emb_model)