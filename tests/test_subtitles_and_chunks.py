from pathlib import Path

from src.ingestion.video_downloader import parse_subtitle_file
from src.models import TranscriptSegment, VideoMetadata
from src.rag.vector_store import build_timestamped_documents


def test_parse_vtt_deduplicates_rolling_lines(tmp_path: Path):
    vtt_file = tmp_path / "sample.vtt"
    vtt_file.write_text(
        """WEBVTT

00:00:01.000 --> 00:00:03.000
Welcome to RAG

00:00:03.000 --> 00:00:05.000
Welcome to RAG
Today we learn ChromaDB

00:00:05.000 --> 00:00:08.000
Today we learn ChromaDB
""",
        encoding="utf-8",
    )
    segments = parse_subtitle_file(vtt_file)
    assert len(segments) == 2
    assert segments[0].text == "Welcome to RAG"
    assert segments[1].text == "Today we learn ChromaDB"
    assert segments[1].end == 8.0


def test_build_timestamped_documents_preserves_metadata():
    meta = VideoMetadata(
        video_id="vid123",
        url="https://www.youtube.com/watch?v=vid123",
        title="Test Video",
    )
    segments = [
        TranscriptSegment(start=0.0, end=15.0, text="Intro to Python", source="subtitles"),
        TranscriptSegment(start=15.0, end=35.0, text="LangChain setup", source="subtitles"),
        TranscriptSegment(start=50.0, end=70.0, text="Mistral AI prompt", source="subtitles"),
        TranscriptSegment(start=20.0, end=35.0, text="[On-screen text] pip install langchain", source="visual_ocr"),
    ]
    docs = build_timestamped_documents(
        segments, meta, window_seconds=40, overlap_segments=0
    )
    assert len(docs) == 3
    sources = [d.metadata["source"] for d in docs]
    assert "visual_ocr" in sources
    assert docs[0].metadata["start"] == 0.0
    assert "t=20s" in docs[1].metadata["timestamp_url"]
