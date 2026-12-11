"""REST API (for a future Android/web client):  uvicorn api:app --reload"""
from fastapi import FastAPI
from pydantic import BaseModel

from src.ingest import ingest
from src.rag import ask
from src.summarize import summarize

app = FastAPI(title="Edu-VideoRAG API")


class IngestReq(BaseModel):
    source: str
    video_id: str | None = None


class AskReq(BaseModel):
    video_id: str
    question: str


@app.post("/ingest")
def ingest_ep(req: IngestReq):
    return ingest(req.source, req.video_id, progress=lambda *_: None)


@app.post("/ask")
def ask_ep(req: AskReq):
    return ask(req.question, req.video_id)


@app.get("/summary/{video_id}")
def summary_ep(video_id: str):
    return summarize(video_id)
