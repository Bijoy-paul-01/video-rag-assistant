"""Structured domain models for video ingestion, RAG, and export."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VideoMetadata:
    """Metadata extracted from the source video URL."""

    video_id: str
    url: str
    title: str
    channel: str = "Unknown"
    duration_seconds: float = 0.0
    upload_date: str = ""
    description: str = ""
    thumbnail_url: str = ""
    source_type: str = "subtitles"  # 'subtitles' or 'whisper'


@dataclass
class TranscriptSegment:
    """A single timestamped transcript or OCR segment."""

    start: float
    end: float
    text: str
    source: str = "transcript"  # 'subtitles', 'whisper', or 'visual_ocr'

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class VisualFrameNote:
    """OCR result extracted from a sampled video frame."""

    timestamp: float
    text: str
    frame_path: str = ""
    confidence: float = 0.0


@dataclass
class TopicChapter:
    """A structured topic/chapter with start timestamp and summary."""

    timestamp: float
    title: str
    summary: str


@dataclass
class Citation:
    """A timestamped source snippet supporting an answer."""

    start: float
    end: float
    text: str
    source: str
    timestamp_url: str = ""


@dataclass
class ChatMessage:
    """A Q&A conversation turn."""

    role: str  # 'user' or 'assistant'
    content: str
    citations: list[Citation] = field(default_factory=list)


@dataclass
class VideoAnalysisResult:
    """Complete processed video state stored per session/video."""

    metadata: VideoMetadata
    segments: list[TranscriptSegment]
    visual_notes: list[VisualFrameNote] = field(default_factory=list)
    summary: str = ""
    topics: list[TopicChapter] = field(default_factory=list)
    collection_name: str = ""
    chunk_count: int = 0
