"""
test_chunker.py

Unit tests for ingestion/chunker.py. These don't require any API keys or
external services since chunking is pure logic over TranscriptSegment data.
"""

import pytest

from ingestion.types import TranscriptSegment
from ingestion.chunker import chunk_transcript


def make_segments():
    """10 segments of 10s each, covering 0s-100s, one word per segment."""
    return [
        TranscriptSegment(start=i * 10.0, end=(i + 1) * 10.0, text=f"word{i}")
        for i in range(10)
    ]


def test_chunk_transcript_covers_full_duration():
    segments = make_segments()
    chunks = chunk_transcript(segments, video_id="vid1", target_chunk_seconds=30, overlap_seconds=10)

    assert len(chunks) > 0
    assert chunks[0].start_time == pytest.approx(0.0)
    assert chunks[-1].end_time == pytest.approx(100.0)


def test_chunks_have_expected_overlap():
    segments = make_segments()
    chunks = chunk_transcript(segments, video_id="vid1", target_chunk_seconds=30, overlap_seconds=10)

    # Each chunk after the first should start before the previous chunk ends,
    # confirming overlap is actually applied.
    for prev, curr in zip(chunks, chunks[1:]):
        assert curr.start_time < prev.end_time


def test_chunk_ids_are_unique_and_ordered():
    segments = make_segments()
    chunks = chunk_transcript(segments, video_id="vid1", target_chunk_seconds=30, overlap_seconds=10)

    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids == sorted(ids)


def test_timestamp_label_formats_mmss():
    segments = make_segments()
    chunks = chunk_transcript(segments, video_id="vid1", target_chunk_seconds=30, overlap_seconds=10)

    # First chunk starts at 0s -> [00:00]
    assert chunks[0].timestamp_label() == "[00:00]"


def test_empty_segments_returns_empty_list():
    assert chunk_transcript([], video_id="vid1") == []


def test_overlap_must_be_smaller_than_chunk_size():
    segments = make_segments()
    with pytest.raises(ValueError):
        chunk_transcript(segments, video_id="vid1", target_chunk_seconds=10, overlap_seconds=10)
