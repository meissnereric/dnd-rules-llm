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
from dnd.utils.utils import smart_chunk_text, chunk_by_chars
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




# (All text processing moved to dnd.utils.utils.smart_chunk_text)


async def embed_upsert(collection: str, docs: List[Document], batch: int = 256, chunk_size: int | None = None, overlap: int | None = None):
    ensure_collection(collection, embedder.dim)
    # chunk texts
    chunks: List[Document] = []
    for d in docs:
        csize = chunk_size or settings.chunk_chars
        ov = overlap or settings.chunk_overlap
        units = smart_chunk_text(d.page_content, csize, ov)
        avg = (sum(len(u[1]) for u in units) / max(1, len(units))) if units else 0
        fallback_used = False
        if avg and avg < 800 and len(units) >= 20:
            units = [("", c) for c in chunk_by_chars(d.page_content, csize, ov)]
            avg = (sum(len(u[1]) for u in units) / max(1, len(units))) if units else 0
            fallback_used = True
        src = d.metadata.get('path', d.metadata.get('source',''))
        page = d.metadata.get('page', '-')
        note = " fallback=naive" if fallback_used else ""
        rprint(f"[green]chunk[/green] source={src} page={page} sections?={(sum(1 for t,_ in units if t))} chunks={len(units)} avg_chars={avg:.1f}{note}")
        for title, c in tqdm(units, desc=f"build-chunks p{page}", leave=False):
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