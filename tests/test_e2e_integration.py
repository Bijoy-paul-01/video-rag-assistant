import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.embeddings import FakeEmbeddings
from streamlit.testing.v1 import AppTest

from src.config import resolve_ffmpeg_binary
from src.ingestion.audio_transcriber import extract_audio_wav
from src.models import (
    ChatMessage,
    Citation,
    TopicChapter,
    TranscriptSegment,
    VideoAnalysisResult,
    VideoMetadata,
    VisualFrameNote,
)
from src.rag.vector_store import VideoVectorStore, build_timestamped_documents


def test_ffmpeg_extract_audio_wav_from_mp4(tmp_path: Path):
    ffmpeg_bin = resolve_ffmpeg_binary()
    assert ffmpeg_bin is not None

    sample_mp4 = tmp_path / "sample.mp4"
    # Generate a 2-second synthetic MP4 containing both video and audio streams.
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=320x240:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:v",
        "mpeg4",
        "-c:a",
        "aac",
        str(sample_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert sample_mp4.exists()

    wav_path = extract_audio_wav(sample_mp4, tmp_path / "extracted.wav")
    assert wav_path.exists()
    assert wav_path.stat().st_size > 16000  # 16kHz 16-bit mono * 2s ~ 64KB


def test_streamlit_ui_renders_and_handles_analysis_state(tmp_path: Path):
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("AI-Powered Video RAG Assistant" in t.value for t in at.title)

    # Clicking Analyze Video without URL should show a warning, not crash.
    analyze_btn = next(b for b in at.button if b.label == "Analyze Video")
    analyze_btn.click().run()
    assert not at.exception
    assert len(at.warning) >= 1

    # Populate session state with a realistic indexed video & verify all tabs render cleanly.
    meta = VideoMetadata(
        video_id="ui_test_vid",
        url="https://www.youtube.com/watch?v=ui_test_vid",
        title="LangChain & ChromaDB Deep Dive",
        channel="Tech Channel",
        duration_seconds=180.0,
        source_type="subtitles",
    )
    segments = [
        TranscriptSegment(
            start=5.0,
            end=25.0,
            text="ChromaDB stores Hugging Face vector embeddings locally.",
            source="subtitles",
        ),
        TranscriptSegment(
            start=40.0,
            end=60.0,
            text="Mistral AI synthesizes answers with exact timestamps.",
            source="subtitles",
        ),
    ]
    docs = build_timestamped_documents(segments, meta)
    with patch(
        "src.rag.vector_store.HuggingFaceEmbeddings",
        return_value=FakeEmbeddings(size=32),
    ):
        store_mgr = VideoVectorStore(persist_directory=tmp_path / "ui_chroma")
        chroma_store, coll_name = store_mgr.index_documents(meta.video_id, docs)

    analysis = VideoAnalysisResult(
        metadata=meta,
        segments=segments,
        visual_notes=[
            VisualFrameNote(timestamp=12.0, text="ChromaDB Pipeline", confidence=0.92)
        ],
        summary="**Overview**: Explains ChromaDB and Mistral AI.",
        topics=[
            TopicChapter(
                timestamp=5.0,
                title="Vector Storage",
                summary="Covers Hugging Face embeddings in ChromaDB.",
            )
        ],
        collection_name=coll_name,
        chunk_count=len(docs),
    )

    at.session_state["analysis"] = analysis
    at.session_state["chroma_store"] = chroma_store
    at.session_state["chat_history"] = [
        ChatMessage(role="user", content="What vector database is used?"),
        ChatMessage(
            role="assistant",
            content="ChromaDB is used at [00:05].",
            citations=[
                Citation(
                    start=5.0,
                    end=25.0,
                    text=docs[0].page_content,
                    source="subtitles",
                    timestamp_url="https://www.youtube.com/watch?v=ui_test_vid&t=5s",
                )
            ],
        ),
    ]
    at.run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert any("LangChain & ChromaDB Deep Dive" in s.value for s in at.subheader)
