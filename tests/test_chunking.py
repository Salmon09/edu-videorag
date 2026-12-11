from src.chunking import Segment, chunk_segments, fmt_ts
from src.rag import cited_seconds


def segs(n, dur=10):
    return [Segment(i * dur, (i + 1) * dur, f"s{i}") for i in range(n)]


def test_windows_cover_everything_and_overlap():
    chunks = chunk_segments(segs(30), "v", chunk_sec=60, overlap_sec=10)
    assert chunks[0].start == 0 and chunks[-1].end == 300
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end  # overlap
    assert all("s29" in c.text for c in chunks[-1:])


def test_long_single_segment_does_not_loop():
    chunks = chunk_segments([Segment(0, 500, "long"), Segment(500, 510, "x")], "v", 60, 10)
    assert len(chunks) == 2


def test_empty():
    assert chunk_segments([], "v") == []


def test_timestamps():
    assert fmt_ts(754) == "12:34"
    assert fmt_ts(3725) == "1:02:05"
    assert cited_seconds("A [12:34] and B [1:02:05].") == [754, 3725]


def test_grouped_citations():
    assert cited_seconds("x [07:38, 08:31] y [03:47]") == [227, 458, 511]
