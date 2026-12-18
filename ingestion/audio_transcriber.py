"""
audio_transcriber.py

Extracts audio from a video and transcribes it using faster-whisper,
producing timestamped segments. These timestamps are what let the
doubt-resolver agent later cite [mm:ss] references back to the source video.
"""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import List

from faster_whisper import WhisperModel

from ingestion.types import TranscriptSegment
from utils.error_handlers import TranscriptionError, retry
from utils.logger import get_logger

logger = get_logger(__name__)

TRANSCRIPTS_DIR = Path("data/transcripts")

_model_cache = {}


def _get_model(model_size: str, device: str = "cpu", compute_type: str = "int8") -> WhisperModel:
    """
    Load (and cache) a faster-whisper model. int8 compute type keeps this
    usable on CPU-only machines without a meaningful quality hit for
    lecture-style speech.
    """
    cache_key = (model_size, device, compute_type)
    if cache_key not in _model_cache:
        logger.info(f"Loading faster-whisper model '{model_size}' (device={device})")
        _model_cache[cache_key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _model_cache[cache_key]


@retry(exceptions=(RuntimeError, OSError), max_attempts=2)
def transcribe_video(
    video_path: Path,
    video_id: str,
    model_size: str = None,
    force: bool = False,
) -> List[TranscriptSegment]:
    """
    Transcribe a video file's audio track into timestamped segments.

    Results are cached to data/transcripts/{video_id}.json so re-running
    the pipeline on the same video doesn't re-transcribe (Whisper is the
    most expensive step in ingestion).
    """
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = TRANSCRIPTS_DIR / f"{video_id}.json"

    if cache_path.exists() and not force:
        logger.info(f"Using cached transcript for {video_id}")
        with open(cache_path, "r", encoding="utf-8") as f:
            raw_segments = json.load(f)
        return [TranscriptSegment(**seg) for seg in raw_segments]

    model_size = model_size or os.getenv("OPENAI_WHISPER_MODEL", "base")
    model = _get_model(model_size)

    logger.info(f"Transcribing {video_path} (this may take a while on CPU)...")
    segments_iter, info = model.transcribe(str(video_path), vad_filter=True)

    segments: List[TranscriptSegment] = [
        TranscriptSegment(start=seg.start, end=seg.end, text=seg.text.strip())
        for seg in segments_iter
    ]

    if not segments:
        raise TranscriptionError(f"Whisper produced no segments for {video_path}")

    logger.info(
        f"Transcribed {len(segments)} segments "
        f"(detected language: {info.language}, duration: {info.duration:.1f}s)"
    )

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump([asdict(seg) for seg in segments], f, ensure_ascii=False, indent=2)

    return segments
