"""Mistral AI + LangChain assistant for video summarization, topic extraction, and timestamped Q&A."""

from __future__ import annotations

import json
import re
from typing import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

from src.models import ChatMessage, Citation, TopicChapter, TranscriptSegment, VideoMetadata
from src.utils import build_timestamp_url, format_timestamp, parse_timestamp_to_seconds


_SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert AI Video Analyst. Given a timestamped video transcript "
            "(and optional on-screen OCR notes), produce:\n"
            "1. A clear, well-structured Markdown summary covering: **Overview**, "
            "**Key Takeaways** (bullet points with `[MM:SS]` timestamps), and **Detailed Breakdown**.\n"
            "2. A JSON array of 4-8 main topics/chapters.\n\n"
            "Format your response EXACTLY with these two sections:\n"
            "### SUMMARY\n"
            "<markdown summary>\n\n"
            "### TOPICS_JSON\n"
            "```json\n"
            '[{"timestamp": "MM:SS", "title": "Topic title", "summary": "1-2 sentence explanation"}]\n'
            "```",
        ),
        (
            "human",
            "Video Title: {title}\n"
            "Channel: {channel}\n"
            "Duration: {duration}\n\n"
            "Timestamped Content:\n{transcript_text}",
        ),
    ]
)

_QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an AI-Powered Video RAG Assistant. Answer the user's question about the video "
            "using ONLY the provided retrieved video excerpts (spoken transcript and on-screen OCR text).\n\n"
            "Rules:\n"
            "- Always cite exact timestamps inline in `[MM:SS]` or `[HH:MM:SS]` format whenever referring to "
            "facts, explanations, or topics from the video.\n"
            "- If the user asks where a topic is discussed, list each relevant timestamp and explain what happens there.\n"
            "- If the retrieved excerpts do not contain enough information to answer, say so honestly instead of guessing.\n"
            "- Keep explanations clear, structured, and helpful.",
        ),
        (
            "human",
            "Video Title: {title}\n\n"
            "Recent Conversation:\n{chat_history}\n\n"
            "Retrieved Video Excerpts:\n{context}\n\n"
            "User Question: {question}",
        ),
    ]
)


def _condense_segments_for_summary(
    segments: Sequence[TranscriptSegment],
    max_chars: int = 24000,
) -> str:
    """Format timestamped segments and evenly sample if transcript exceeds prompt budget."""
    lines = [
        f"[{format_timestamp(s.start)}] ({s.source}) {s.text}"
        for s in segments
        if s.text.strip()
    ]
    full_text = "\n".join(lines)
    if len(full_text) <= max_chars:
        return full_text

    # Evenly sample lines across the entire video timeline so all chapters are represented.
    step = max(2, len(lines) // 220)
    sampled = lines[::step]
    if lines[-1] not in sampled:
        sampled.append(lines[-1])
    condensed = "\n".join(sampled)
    return condensed[:max_chars]


def _parse_summary_and_topics(raw_output: str) -> tuple[str, list[TopicChapter]]:
    """Parse LLM response into (summary_markdown, list[TopicChapter])."""
    summary = raw_output.strip()
    topics: list[TopicChapter] = []

    if "### TOPICS_JSON" in raw_output:
        parts = raw_output.split("### TOPICS_JSON", 1)
        summary = parts[0].replace("### SUMMARY", "").strip()
        json_block = parts[1]
        match = re.search(r"\[[\s\S]*\]", json_block)
        if match:
            try:
                parsed = json.loads(match.group(0))
                for item in parsed:
                    ts_raw = str(item.get("timestamp", "00:00"))
                    try:
                        ts_sec = parse_timestamp_to_seconds(ts_raw)
                    except Exception:
                        ts_sec = 0.0
                    topics.append(
                        TopicChapter(
                            timestamp=ts_sec,
                            title=str(item.get("title", "Topic")).strip(),
                            summary=str(item.get("summary", "")).strip(),
                        )
                    )
            except Exception:
                pass
    else:
        summary = summary.replace("### SUMMARY", "").strip()

    return summary, topics


def _format_chat_history(history: Sequence[ChatMessage], max_turns: int = 4) -> str:
    if not history:
        return "None"
    recent = history[-(max_turns * 2) :]
    return "\n".join(f"{m.role.capitalize()}: {m.content}" for m in recent)


class VideoRAGAssistant:
    """Orchestrates summarization, topic discovery, and timestamped RAG Q&A via Mistral AI."""

    def __init__(
        self,
        mistral_api_key: str,
        model_name: str = "mistral-small-latest",
        temperature: float = 0.2,
    ) -> None:
        if not mistral_api_key or not mistral_api_key.strip():
            raise ValueError("MISTRAL_API_KEY is required.")
        self.llm = ChatMistralAI(
            api_key=mistral_api_key.strip(),
            model=model_name,
            temperature=temperature,
        )
        self.parser = StrOutputParser()

    def generate_summary_and_topics(
        self,
        metadata: VideoMetadata,
        segments: Sequence[TranscriptSegment],
    ) -> tuple[str, list[TopicChapter]]:
        """Generate a comprehensive summary and timestamped chapter breakdown."""
        if not segments:
            return "No transcript or visual text could be extracted from this video.", []

        transcript_text = _condense_segments_for_summary(segments)
        chain = _SUMMARY_PROMPT | self.llm | self.parser
        raw = chain.invoke(
            {
                "title": metadata.title,
                "channel": metadata.channel,
                "duration": format_timestamp(metadata.duration_seconds),
                "transcript_text": transcript_text,
            }
        )
        return _parse_summary_and_topics(raw)

    def answer_question(
        self,
        question: str,
        vector_store: Chroma,
        metadata: VideoMetadata,
        chat_history: Sequence[ChatMessage] = (),
        top_k: int = 5,
    ) -> tuple[str, list[Citation]]:
        """Retrieve relevant video chunks from ChromaDB and answer with timestamp citations."""
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )
        docs: list[Document] = retriever.invoke(question)

        # Sort retrieved docs chronologically for coherent narrative context.
        docs.sort(key=lambda d: float(d.metadata.get("start", 0.0)))

        context_blocks: list[str] = []
        citations: list[Citation] = []
        for doc in docs:
            start = float(doc.metadata.get("start", 0.0))
            end = float(doc.metadata.get("end", start))
            source = str(doc.metadata.get("source", "transcript"))
            ts_url = str(
                doc.metadata.get("timestamp_url")
                or build_timestamp_url(metadata.url, start)
            )
            context_blocks.append(doc.page_content)
            citations.append(
                Citation(
                    start=start,
                    end=end,
                    text=doc.page_content,
                    source=source,
                    timestamp_url=ts_url,
                )
            )

        context_text = "\n\n".join(context_blocks) if context_blocks else "No matching excerpts found."
        chain = _QA_PROMPT | self.llm | self.parser
        answer = chain.invoke(
            {
                "title": metadata.title,
                "chat_history": _format_chat_history(chat_history),
                "context": context_text,
                "question": question,
            }
        )
        return answer.strip(), citations
