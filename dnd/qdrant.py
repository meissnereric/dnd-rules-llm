from __future__ import annotations
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from dnd.utils.settings import settings
import argparse


# --- Qdrant -----------------------------------------------------
qdrant = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
def ensure_collection(name: str, vector_size: int):
    exists = False
    try:
        _ = qdrant.get_collection(name)
        exists = True
    except Exception:
        exists = False
    if not exists:
        qdrant.recreate_collection(
            collection_name=name,
            vectors_config=qmodels.VectorParams(size=vector_size, distance=qmodels.Distance.COSINE),
            on_disk_payload=True,
        )
        # Payload index for keyword queries
        qdrant.create_payload_index(name, field_name="text", field_schema=qmodels.PayloadSchemaType.TEXT)
        qdrant.create_payload_index(name, field_name="source", field_schema=qmodels.PayloadSchemaType.KEYWORD)
        qdrant.create_payload_index(name, field_name="meta", field_schema=qmodels.PayloadSchemaType.TEXT)



if __name__ == "__main__":
    from dnd.embed import embedder
    parser = argparse.ArgumentParser(description="Qdrant collection debug utilities")
    parser.add_argument("--name", default="dnd-srd", help="Collection name")
    parser.add_argument("--clear", action="store_true", help="Delete and recreate the collection before printing info")
    args = parser.parse_args()

    name = args.name

    if args.clear:
        try:
            qdrant.delete_collection(collection_name=name)
            print(f"Deleted collection '{name}'")
        except Exception as e:
            print(f"[warn] delete_collection failed (may not exist): {e}")
        ensure_collection(name, embedder.dim)
    else:
        ensure_collection(name, embedder.dim)
    try:
        coll = qdrant.get_collection(name)
        info = {
            "vectors_size": coll.vectors_count,
            "segments_count": getattr(coll, "segments_count", None),
            "status": str(getattr(coll, "status", "")),
        }
        cnt = qdrant.count(collection_name=name, exact=True).count
        print(f"Collection '{name}': points={cnt}, info={info}")

        # Fetch a few sample payloads
        points, next_page = qdrant.scroll(
            collection_name=name,
            with_payload=True,
            with_vectors=False,
            limit=5,
        )
        print(f"Sample {len(points)} payloads:")
        for p in points:
            payload = p.payload or {}
            text = payload.get("text", "")
            preview = (text[:500] + "…") if len(text) > 500 else text
            print({
                "id": p.id,
                "source": payload.get("source"),
                "path": payload.get("path"),
                "page": payload.get("page"),
                "text_preview": preview.replace("\n", " ")
            })
    except Exception as e:
        print(f"[qdrant debug] error: {e}")