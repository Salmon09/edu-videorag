"""Pinecone vector store: one namespace per video."""
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec

from . import config
from .chunking import Chunk


@lru_cache(maxsize=1)
def _index():
    if not config.PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY is not set (see .env.example)")
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    if not pc.has_index(config.PINECONE_INDEX):
        pc.create_index(
            name=config.PINECONE_INDEX,
            dimension=config.EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
        )
    return pc.Index(config.PINECONE_INDEX)


def clear_video(video_id: str) -> None:
    """Remove every vector of one lecture (no-op if the namespace does not exist yet)."""
    try:
        _index().delete(delete_all=True, namespace=video_id)
    except Exception as e:  # noqa: BLE001  Pinecone raises NotFound for an empty namespace
        if "not found" not in str(e).lower() and "404" not in str(e):
            raise


WEB_NAMESPACE = "web"  # every YouTube video found by "Ask anything" shares one namespace


def upsert_chunks(chunks: list[Chunk], vectors: list[list[float]],
                  namespace: str | None = None, extra: dict | None = None) -> None:
    items = [{
        "id": c.chunk_id,
        "values": v,
        "metadata": {"video_id": c.video_id, "start": c.start, "end": c.end, "text": c.text,
                     **(extra or {})},
    } for c, v in zip(chunks, vectors)]
    for i in range(0, len(items), 100):
        _index().upsert(vectors=items[i:i + 100], namespace=namespace or chunks[0].video_id)


def query(vector: list[float], video_id: str, top_k: int) -> list[dict]:
    res = _index().query(vector=vector, top_k=top_k, include_metadata=True, namespace=video_id)
    return [{"id": m.id, "score": m.score, **m.metadata} for m in res.matches]


SYLLABUS_NAMESPACE = "sppu"  # the curated SPPU lecture library


def query_filtered(vector: list[float], top_k: int, namespace: str,
                   flt: dict | None = None) -> list[dict]:
    res = _index().query(vector=vector, top_k=top_k, include_metadata=True,
                         namespace=namespace, filter=flt or None)
    return [{"id": m.id, "score": m.score, **m.metadata} for m in res.matches]


def has_vector(vector_id: str, namespace: str) -> bool:
    return bool(_index().fetch(ids=[vector_id], namespace=namespace).vectors)


def query_videos(vector: list[float], video_ids: list[str], top_k: int,
                 namespace: str = WEB_NAMESPACE) -> list[dict]:
    """Search only the given videos inside a shared namespace."""
    res = _index().query(vector=vector, top_k=top_k, include_metadata=True, namespace=namespace,
                         filter={"video_id": {"$in": video_ids}})
    return [{"id": m.id, "score": m.score, **m.metadata} for m in res.matches]
