"""
video_loader.py

Handles accepting a source lecture video (from a file path or an uploaded
file-like object, e.g. from Streamlit's st.file_uploader) and storing it
under data/raw_videos/ with a stable, content-addressed filename so the
same video isn't reprocessed twice.
"""

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Union

from utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
RAW_VIDEOS_DIR = Path("data/raw_videos")


@dataclass
class LoadedVideo:
    """Metadata about a video that has been accepted into the pipeline."""
    video_id: str          # short content hash, used as the key across the pipeline
    original_name: str
    stored_path: Path


class UnsupportedVideoFormat(ValueError):
    """Raised when a file extension isn't in SUPPORTED_EXTENSIONS."""


def _hash_file(file_obj: BinaryIO, chunk_size: int = 8192) -> str:
    """Compute a short sha256 hash of file contents without loading it all into memory."""
    hasher = hashlib.sha256()
    for chunk in iter(lambda: file_obj.read(chunk_size), b""):
        hasher.update(chunk)
    file_obj.seek(0)
    return hasher.hexdigest()[:16]


def _validate_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedVideoFormat(
            f"'{ext}' is not supported. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return ext


def load_from_path(source_path: Union[str, Path]) -> LoadedVideo:
    """
    Register a video that already exists on disk (e.g. CLI/batch usage).
    Copies it into data/raw_videos/ under a content-hashed filename.
    """
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"No such file: {source_path}")

    ext = _validate_extension(source_path.name)

    RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    with open(source_path, "rb") as f:
        video_id = _hash_file(f)

    dest_path = RAW_VIDEOS_DIR / f"{video_id}{ext}"
    if not dest_path.exists():
        shutil.copy2(source_path, dest_path)
        logger.info(f"Stored new video '{source_path.name}' as {dest_path}")
    else:
        logger.info(f"Video '{source_path.name}' already ingested as {dest_path} (skipping copy)")

    return LoadedVideo(video_id=video_id, original_name=source_path.name, stored_path=dest_path)


def load_from_upload(uploaded_file: BinaryIO, filename: str) -> LoadedVideo:
    """
    Register a video coming from an in-memory upload (e.g. Streamlit's
    UploadedFile, which behaves like a BinaryIO / file-like object).
    """
    ext = _validate_extension(filename)

    RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    video_id = _hash_file(uploaded_file)

    dest_path = RAW_VIDEOS_DIR / f"{video_id}{ext}"
    if not dest_path.exists():
        with open(dest_path, "wb") as out:
            shutil.copyfileobj(uploaded_file, out)
        logger.info(f"Stored uploaded video '{filename}' as {dest_path}")
    else:
        logger.info(f"Uploaded video '{filename}' already ingested as {dest_path} (skipping write)")

    return LoadedVideo(video_id=video_id, original_name=filename, stored_path=dest_path)
