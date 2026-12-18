"""
types.py

Shared, dependency-light data classes for the ingestion pipeline.
Kept separate from audio_transcriber.py / frame_extractor.py so that
modules which only need these types (e.g. chunker.py, tests) don't have
to import faster_whisper or opencv-python just to get a dataclass.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class TranscriptSegment:
    """A single Whisper segment with start/end time in seconds and text."""
    start: float
    end: float
    text: str

    def timestamp_label(self) -> str:
        """Render the segment's start time as [mm:ss] for citations."""
        minutes, seconds = divmod(int(self.start), 60)
        return f"[{minutes:02d}:{seconds:02d}]"


@dataclass
class ExtractedFrame:
    """A single sampled video frame with its timestamp and stored path."""
    timestamp: float       # seconds into the video
    frame_path: Path

    def timestamp_label(self) -> str:
        minutes, seconds = divmod(int(self.timestamp), 60)
        return f"[{minutes:02d}:{seconds:02d}]"


@dataclass
class TranscriptChunk:
    """A chunk of contiguous transcript text ready for embedding."""
    video_id: str
    chunk_id: str
    text: str
    start_time: float      # seconds, start of the chunk (used for citations)
    end_time: float         # seconds, end of the chunk

    def timestamp_label(self) -> str:
        minutes, seconds = divmod(int(self.start_time), 60)
        return f"[{minutes:02d}:{seconds:02d}]"
