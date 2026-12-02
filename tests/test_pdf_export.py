from src.export.pdf_exporter import export_analysis_to_pdf_bytes
from src.models import (
    ChatMessage,
    Citation,
    TopicChapter,
    TranscriptSegment,
    VideoAnalysisResult,
    VideoMetadata,
    VisualFrameNote,
)


def test_export_analysis_to_pdf_bytes():
    meta = VideoMetadata(
        video_id="pdf_vid",
        url="https://www.youtube.com/watch?v=pdf_vid",
        title="Transformers & Attention <Deep Dive>",
        channel="AI Lab",
        duration_seconds=320.0,
        source_type="whisper",
    )
    analysis = VideoAnalysisResult(
        metadata=meta,
        segments=[
            TranscriptSegment(start=0.0, end=20.0, text="Attention is all you need.", source="whisper")
        ],
        visual_notes=[
            VisualFrameNote(timestamp=42.0, text="Q * K^T / sqrt(d_k)", confidence=0.95)
        ],
        summary="**Overview**\n- Explains self-attention & scaling <details>.",
        topics=[
            TopicChapter(timestamp=15.0, title="Self-Attention", summary="Computes Q, K, V matrices.")
        ],
        collection_name="video_pdf_vid",
        chunk_count=3,
    )
    chat = [
        ChatMessage(role="user", content="What is the scaling factor?"),
        ChatMessage(
            role="assistant",
            content="At [00:42], the formula divides by `sqrt(d_k)`.",
            citations=[
                Citation(
                    start=42.0,
                    end=55.0,
                    text="Q * K^T / sqrt(d_k)",
                    source="visual_ocr",
                    timestamp_url="https://www.youtube.com/watch?v=pdf_vid&t=42s",
                )
            ],
        ),
    ]

    pdf_bytes = export_analysis_to_pdf_bytes(analysis, chat)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500
