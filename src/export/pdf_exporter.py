"""Generate styled PDF reports of video summaries, topics, visual OCR, and Q&A using ReportLab."""

from __future__ import annotations

import io
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.models import ChatMessage, VideoAnalysisResult
from src.utils import format_timestamp


def _md_to_reportlab_html(text: str) -> str:
    """Escape XML entities and render basic markdown bold/code safely for ReportLab Paragraphs."""
    safe = escape(text)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", safe)
    return safe


def export_analysis_to_pdf_bytes(
    analysis: VideoAnalysisResult,
    chat_history: list[ChatMessage] | None = None,
) -> bytes:
    """Render video summary, topics, Q&A history, and visual OCR notes into PDF bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=f"Video RAG Report - {analysis.metadata.title}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=14,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyCopy",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#334155"),
        spaceAfter=4,
    )
    meta_style = ParagraphStyle(
        "MetaCopy",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569"),
    )

    story = []
    meta = analysis.metadata

    # Title & Metadata
    story.append(Paragraph("AI-Powered Video RAG Report", title_style))
    story.append(Paragraph(_md_to_reportlab_html(meta.title), h2_style))

    meta_rows = [
        ["Channel / Uploader", _md_to_reportlab_html(meta.channel)],
        ["Duration", format_timestamp(meta.duration_seconds)],
        ["Transcript Source", meta.source_type.upper()],
        ["Indexed Chunks", str(analysis.chunk_count)],
        ["Source URL", _md_to_reportlab_html(meta.url)],
    ]
    meta_table = Table(
        [[Paragraph(f"<b>{k}</b>", meta_style), Paragraph(v, meta_style)] for k, v in meta_rows],
        colWidths=[1.6 * inch, 5.4 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # Summary Section
    story.append(Paragraph("Executive Summary & Breakdown", h2_style))
    for line in (analysis.summary or "No summary generated.").splitlines():
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 4))
            continue
        if stripped.startswith("#"):
            heading_text = stripped.lstrip("#").strip()
            story.append(Paragraph(f"<b>{_md_to_reportlab_html(heading_text)}</b>", body_style))
        elif stripped.startswith(("- ", "* ")):
            bullet_body = _md_to_reportlab_html(stripped[2:].strip())
            story.append(Paragraph(f"• {bullet_body}", body_style))
        else:
            story.append(Paragraph(_md_to_reportlab_html(stripped), body_style))

    # Topics & Chapters
    if analysis.topics:
        story.append(Paragraph("Topics & Timestamped Chapters", h2_style))
        topic_rows = [
            [
                Paragraph("<b>Timestamp</b>", meta_style),
                Paragraph("<b>Topic</b>", meta_style),
                Paragraph("<b>Description</b>", meta_style),
            ]
        ]
        for topic in analysis.topics:
            topic_rows.append(
                [
                    Paragraph(format_timestamp(topic.timestamp), meta_style),
                    Paragraph(_md_to_reportlab_html(topic.title), meta_style),
                    Paragraph(_md_to_reportlab_html(topic.summary), meta_style),
                ]
            )
        topic_table = Table(topic_rows, colWidths=[0.9 * inch, 1.9 * inch, 4.2 * inch])
        topic_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(topic_table)

    # Q&A Conversation History
    if chat_history:
        story.append(Paragraph("Q&A Conversation History", h2_style))
        for msg in chat_history:
            speaker = "User" if msg.role == "user" else "Video RAG Assistant"
            story.append(
                Paragraph(
                    f"<b>{speaker}:</b> {_md_to_reportlab_html(msg.content)}",
                    body_style,
                )
            )
            if msg.citations:
                ts_labels = ", ".join(
                    f"[{format_timestamp(c.start)}-{format_timestamp(c.end)}]"
                    for c in msg.citations
                )
                story.append(
                    Paragraph(
                        f"<i>Cited Timestamps: {escape(ts_labels)}</i>",
                        meta_style,
                    )
                )
            story.append(Spacer(1, 4))

    # Visual OCR Notes
    if analysis.visual_notes:
        story.append(Paragraph("Visual Analysis (On-Screen OCR Highlights)", h2_style))
        for note in analysis.visual_notes[:20]:
            ts = format_timestamp(note.timestamp)
            story.append(
                Paragraph(
                    f"<b>[{ts}]</b> {_md_to_reportlab_html(note.text)}",
                    meta_style,
                )
            )

    doc.build(story)
    return buffer.getvalue()
