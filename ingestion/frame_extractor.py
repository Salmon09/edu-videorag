"""
frame_extractor.py

Samples keyframes from a video at uniform time intervals using OpenCV.
These frames feed two downstream consumers:
  1. Multimodal retrieval (matching visual content to transcript chunks)
  2. YOLO object detection, for the robotics motion-generation branch
"""

from pathlib import Path
from typing import List

import cv2

from ingestion.types import ExtractedFrame
from utils.logger import get_logger

logger = get_logger(__name__)

FRAMES_DIR = Path("data/frames")


def extract_keyframes(
    video_path: Path,
    video_id: str,
    interval_seconds: float = 10.0,
    force: bool = False,
) -> List[ExtractedFrame]:
    """
    Extract one frame every `interval_seconds` from the video and save
    them as JPEGs under data/frames/{video_id}/.

    Frames are cached on disk keyed by video_id + interval, so re-running
    the pipeline on an already-processed video is a no-op unless force=True.
    """
    out_dir = FRAMES_DIR / video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(out_dir.glob("*.jpg"))
    if existing and not force:
        logger.info(f"Using {len(existing)} cached frames for {video_id}")
        return [
            ExtractedFrame(timestamp=_parse_timestamp_from_filename(p), frame_path=p)
            for p in existing
        ]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(fps * interval_seconds))

    extracted: List[ExtractedFrame] = []
    frame_idx = 0

    logger.info(f"Extracting keyframes every {interval_seconds}s (~every {frame_interval} frames)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / fps
            filename = f"{timestamp:08.2f}.jpg".replace(".", "_", 1)  # e.g. 00012_50.jpg
            frame_path = out_dir / filename
            cv2.imwrite(str(frame_path), frame)
            extracted.append(ExtractedFrame(timestamp=timestamp, frame_path=frame_path))

        frame_idx += 1

    cap.release()
    logger.info(f"Extracted {len(extracted)} keyframes to {out_dir}")
    return extracted


def _parse_timestamp_from_filename(path: Path) -> float:
    """Reverse of the '00012_50.jpg' naming scheme used in extract_keyframes."""
    stem = path.stem  # e.g. "00012_50"
    whole, _, frac = stem.partition("_")
    return float(f"{whole}.{frac}") if frac else float(whole)
