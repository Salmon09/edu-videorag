"""
chunker.py

Groups raw Whisper segments (typically a few seconds each) into larger,
embedding-ready chunks. Individual segments are usually too short and too
choppy to embed well on their own; chunking with overlap gives the
retriever more coherent semantic units while preserving the [mm:ss]
timestamp of the chunk's start for citation purposes.
"""

from typing import List

from ingestion.types import TranscriptChunk, TranscriptSegment
from utils.logger import get_logger

logger = get_logger(__name__)


def chunk_transcript(
    segments: List[TranscriptSegment],
    video_id: str,
    target_chunk_seconds: float = 45.0,
    overlap_seconds: float = 10.0,
) -> List[TranscriptChunk]:
    """
    Merge Whisper segments into chunks of roughly `target_chunk_seconds`
    duration, with `overlap_seconds` of overlap between consecutive chunks
    so that content near a chunk boundary isn't lost from retrieval.

    A sliding-window approach over segment start times (rather than a
    fixed segment-count window) keeps chunk length consistent even when
    segment density varies (e.g. fast vs. slow speech).
    """
    if not segments:
        return []

    if overlap_seconds >= target_chunk_seconds:
        raise ValueError("overlap_seconds must be smaller than target_chunk_seconds")

    chunks: List[TranscriptChunk] = []
    chunk_index = 0
    window_start = segments[0].start

    total_duration = segments[-1].end

    while window_start < total_duration:
        window_end = window_start + target_chunk_seconds

        window_segments = [
            seg for seg in segments
            if seg.start < window_end and seg.end > window_start
        ]

        if window_segments:
            text = " ".join(seg.text for seg in window_segments).strip()
            actual_start = window_segments[0].start
            actual_end = window_segments[-1].end

            if text:
                chunks.append(
                    TranscriptChunk(
                        video_id=video_id,
                        chunk_id=f"{video_id}_chunk_{chunk_index:04d}",
                        text=text,
                        start_time=actual_start,
                        end_time=actual_end,
                    )
                )
                chunk_index += 1

        window_start += (target_chunk_seconds - overlap_seconds)

    logger.info(f"Built {len(chunks)} chunks from {len(segments)} segments for video {video_id}")
    return chunks
