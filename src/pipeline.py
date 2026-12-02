"""End-to-end video ingestion, indexing, and summarization pipeline."""

from __future__ import annotations

from typing import Callable

from langchain_chroma import Chroma

from src.config import AppConfig, ensure_directories
from src.ingestion.audio_transcriber import (
    extract_audio_wav,
    transcribe_with_faster_whisper,
)
from src.ingestion.video_downloader import (
    download_audio_track,
    download_video_file,
    extract_subtitles,
    fetch_video_metadata,
)
from src.ingestion.visual_analyzer import analyze_video_visuals
from src.models import TranscriptSegment, VideoAnalysisResult, VisualFrameNote
from src.rag.assistant import VideoRAGAssistant
from src.rag.vector_store import VideoVectorStore, build_timestamped_documents

ProgressCallback = Callable[[str], None]


def process_video_url(
    url: str,
    mistral_api_key: str,
    config: AppConfig | None = None,
    prefer_subtitles: bool = True,
    enable_visual_ocr: bool = True,
    ocr_interval_seconds: int = 15,
    on_progress: ProgressCallback | None = None,
) -> tuple[VideoAnalysisResult, Chroma, VideoVectorStore]:
    """Run full video ingestion, OCR, ChromaDB indexing, and Mistral summarization."""
    ensure_directories()
    cfg = config or AppConfig(mistral_api_key=mistral_api_key)

    def _notify(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    _notify("Fetching video metadata via yt-dlp...")
    metadata = fetch_video_metadata(url)

    segments: list[TranscriptSegment] = []
    if prefer_subtitles:
        _notify("Checking for existing subtitles via yt-dlp...")
        try:
            segments = extract_subtitles(url, metadata.video_id)
        except Exception:
            segments = []

    if segments:
        metadata.source_type = "subtitles"
    else:
        _notify("Downloading audio & extracting WAV via FFmpeg...")
        raw_audio = download_audio_track(url, metadata.video_id)
        wav_path = extract_audio_wav(raw_audio)

        _notify(
            f"Transcribing speech with Faster-Whisper ({cfg.whisper_model_size})..."
        )
        segments = transcribe_with_faster_whisper(
            wav_path, model_size=cfg.whisper_model_size
        )
        metadata.source_type = "whisper"

    visual_notes: list[VisualFrameNote] = []
    if enable_visual_ocr:
        _notify("Downloading video & running OpenCV + OCR visual analysis...")
        try:
            video_path = download_video_file(url, metadata.video_id)
            visual_notes, ocr_segments = analyze_video_visuals(
                video_path=video_path,
                video_id=metadata.video_id,
                interval_seconds=ocr_interval_seconds,
                max_frames=cfg.max_ocr_frames,
            )
            segments.extend(ocr_segments)
        except Exception:
            # Visual OCR is an enrichment step; keep transcript pipeline resilient.
            visual_notes = []

    segments.sort(key=lambda s: s.start)

    _notify("Chunking transcript and indexing Hugging Face embeddings into ChromaDB...")
    docs = build_timestamped_documents(
        segments=segments,
        metadata=metadata,
        window_seconds=cfg.chunk_window_seconds,
        overlap_segments=cfg.chunk_overlap_segments,
    )
    vector_store_mgr = VideoVectorStore(embedding_model_name=cfg.hf_embedding_model)
    chroma_store, collection_name = vector_store_mgr.index_documents(
        video_id=metadata.video_id,
        documents=docs,
    )

    _notify("Generating summary and timestamped topics with Mistral AI...")
    assistant = VideoRAGAssistant(
        mistral_api_key=mistral_api_key,
        model_name=cfg.mistral_model,
    )
    summary, topics = assistant.generate_summary_and_topics(metadata, segments)

    result = VideoAnalysisResult(
        metadata=metadata,
        segments=segments,
        visual_notes=visual_notes,
        summary=summary,
        topics=topics,
        collection_name=collection_name,
        chunk_count=len(docs),
    )
    return result, chroma_store, vector_store_mgr
