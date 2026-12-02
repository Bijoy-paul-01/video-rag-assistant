"""Timestamp-aware chunking, Hugging Face embeddings, and ChromaDB vector store."""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHROMA_DIR, ensure_directories
from src.models import TranscriptSegment, VideoMetadata
from src.utils import build_timestamp_url, format_timestamp, sanitize_collection_name


def build_timestamped_documents(
    segments: list[TranscriptSegment],
    metadata: VideoMetadata,
    window_seconds: int = 45,
    max_chars: int = 1000,
    overlap_segments: int = 1,
) -> list[Document]:
    """Group transcript & visual OCR segments into timestamp-preserving LangChain Documents."""
    if not segments:
        return []

    speech_segments = [s for s in segments if s.source != "visual_ocr"]
    visual_segments = [s for s in segments if s.source == "visual_ocr"]

    docs: list[Document] = []

    def _flush_window(window: list[TranscriptSegment], source_label: str) -> None:
        if not window:
            return
        start = window[0].start
        end = max(seg.end for seg in window)
        ts_start = format_timestamp(start)
        ts_end = format_timestamp(end)
        body = " ".join(seg.text.strip() for seg in window if seg.text.strip())
        if not body:
            return
        content = f"[{ts_start} - {ts_end}] ({source_label}): {body}"
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "video_id": metadata.video_id,
                    "title": metadata.title,
                    "start": float(start),
                    "end": float(end),
                    "timestamp_label": ts_start,
                    "timestamp_url": build_timestamp_url(metadata.url, start),
                    "source": source_label,
                },
            )
        )

    # Chunk spoken transcript segments into time/character windows with overlap.
    idx = 0
    while idx < len(speech_segments):
        window: list[TranscriptSegment] = []
        window_start = speech_segments[idx].start
        char_count = 0
        j = idx

        while j < len(speech_segments):
            seg = speech_segments[j]
            exceeds_time = (seg.end - window_start) > window_seconds and len(window) > 0
            exceeds_chars = (char_count + len(seg.text)) > max_chars and len(window) > 0
            if exceeds_time or exceeds_chars:
                break
            window.append(seg)
            char_count += len(seg.text) + 1
            j += 1

        _flush_window(window, speech_segments[idx].source)
        if j >= len(speech_segments):
            break
        step = max(1, len(window) - overlap_segments)
        idx += step

    # Keep visual OCR segments indexed individually so on-screen text matches precisely.
    for vseg in visual_segments:
        _flush_window([vseg], "visual_ocr")

    docs.sort(key=lambda d: float(d.metadata.get("start", 0.0)))
    return docs


class VideoVectorStore:
    """Manages ChromaDB persistence and Hugging Face semantic retrieval per video."""

    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        persist_directory: Path | None = None,
    ) -> None:
        ensure_directories()
        self.embedding_model_name = embedding_model_name
        self.persist_directory = persist_directory or CHROMA_DIR
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def index_documents(
        self,
        video_id: str,
        documents: list[Document],
        reset_existing: bool = True,
    ) -> tuple[Chroma, str]:
        """Index LangChain Documents into a per-video ChromaDB collection."""
        collection_name = sanitize_collection_name(video_id)
        store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
        )
        if reset_existing:
            try:
                existing_ids = store.get().get("ids", [])
                if existing_ids:
                    store.delete(ids=existing_ids)
            except Exception:
                pass

        if documents:
            ids = [f"{collection_name}_chunk_{i}" for i in range(len(documents))]
            store.add_documents(documents=documents, ids=ids)

        return store, collection_name

    def get_collection(self, collection_name: str) -> Chroma:
        """Load an existing ChromaDB collection."""
        return Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
        )
