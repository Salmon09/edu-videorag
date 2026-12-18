"""REST API (for a future Android/web client):  uvicorn api:app --reload"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import config
from src.ingest import ingest, transcript_path, validate_video_id
from src.rag import ask
from src.summarize import summarize

app = FastAPI(title="Edu-VideoRAG API")


class IngestReq(BaseModel):
    source: str = Field(min_length=1, max_length=2000)
    video_id: str | None = None


class AskReq(BaseModel):
    video_id: str
    question: str = Field(min_length=2, max_length=1000)


def _known(video_id: str) -> str:
    try:
        validate_video_id(video_id)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not transcript_path(video_id).exists():
        raise HTTPException(404, f"Lecture '{video_id}' has not been ingested")
    return video_id


@app.post("/ingest")
def ingest_ep(req: IngestReq):
    if config.DEMO_MODE:
        raise HTTPException(403, "Ingesting is disabled in demo mode")
    try:
        return ingest(req.source, req.video_id, progress=lambda *_: None)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/ask")
def ask_ep(req: AskReq):
    return ask(req.question, _known(req.video_id))


@app.get("/summary/{video_id}")
def summary_ep(video_id: str):
    return summarize(_known(video_id))
