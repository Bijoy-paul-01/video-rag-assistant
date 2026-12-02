"""Streamlit interface for the AI-Powered Video RAG Assistant."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from src.config import AppConfig
from src.export.pdf_exporter import export_analysis_to_pdf_bytes
from src.models import ChatMessage, VideoAnalysisResult
from src.pipeline import process_video_url
from src.rag.assistant import VideoRAGAssistant
from src.utils import build_timestamp_url, format_timestamp

st.set_page_config(
    page_title="AI Video RAG Assistant",
    page_icon="🎬",
    layout="wide",
)


def _init_session_state() -> None:
    defaults = {
        "analysis": None,
        "chroma_store": None,
        "chat_history": [],
        "video_start_time": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _handle_question(
    prompt: str,
    api_key: str,
    mistral_model: str,
    top_k: int,
) -> None:
    analysis: VideoAnalysisResult = st.session_state["analysis"]
    chroma_store = st.session_state["chroma_store"]
    history: list[ChatMessage] = st.session_state["chat_history"]

    history.append(ChatMessage(role="user", content=prompt))
    assistant = VideoRAGAssistant(mistral_api_key=api_key, model_name=mistral_model)
    answer, citations = assistant.answer_question(
        question=prompt,
        vector_store=chroma_store,
        metadata=analysis.metadata,
        chat_history=history[:-1],
        top_k=top_k,
    )
    history.append(ChatMessage(role="assistant", content=answer, citations=citations))


def main() -> None:
    _init_session_state()

    st.title("🎬 AI-Powered Video RAG Assistant")
    st.caption(
        "Paste any video URL to extract transcripts & on-screen OCR, generate a structured summary, "
        "chat with timestamped citations, and export a PDF report."
    )

    with st.sidebar:
        st.header("⚙️ Configuration")
        api_key = st.text_input(
            "Mistral AI API Key",
            value=os.getenv("MISTRAL_API_KEY", ""),
            type="password",
            help="Required for Mistral AI summarization and RAG Q&A.",
        )
        mistral_model = st.selectbox(
            "Mistral Model",
            options=[
                "mistral-small-latest",
                "mistral-medium-latest",
                "mistral-large-latest",
                "open-mistral-nemo",
            ],
            index=0,
        )
        whisper_model = st.selectbox(
            "Faster-Whisper Model (Fallback)",
            options=["tiny", "base", "small", "medium"],
            index=1,
        )
        prefer_subtitles = st.checkbox(
            "Use existing subtitles when available (faster)",
            value=True,
        )
        enable_visual_ocr = st.checkbox(
            "Enable Visual Analysis (OpenCV + OCR)",
            value=True,
        )
        ocr_interval = st.slider(
            "OCR frame sample interval (sec)",
            min_value=10,
            max_value=60,
            value=15,
            step=5,
            disabled=not enable_visual_ocr,
        )
        top_k = st.slider(
            "RAG retrieved chunks (Top-K)",
            min_value=3,
            max_value=10,
            value=5,
        )

        st.divider()
        if st.session_state["analysis"] is not None:
            analysis: VideoAnalysisResult = st.session_state["analysis"]
            pdf_bytes = export_analysis_to_pdf_bytes(
                analysis, st.session_state["chat_history"]
            )
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"{analysis.metadata.video_id}_video_rag_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    # Video URL Input Bar
    col_url, col_btn = st.columns([5, 1])
    with col_url:
        video_url = st.text_input(
            "Video URL",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed",
        )
    with col_btn:
        process_clicked = st.button(
            "Analyze Video", type="primary", use_container_width=True
        )

    if process_clicked:
        if not video_url.strip():
            st.warning("Please enter a valid video URL.")
        elif not api_key.strip():
            st.error("Please provide your Mistral AI API Key in the sidebar or `.env`.")
        else:
            cfg = AppConfig(
                mistral_api_key=api_key.strip(),
                mistral_model=mistral_model,
                whisper_model_size=whisper_model,
                ocr_sample_interval_seconds=ocr_interval,
            )
            with st.status("Processing video pipeline...", expanded=True) as status:
                try:
                    result, chroma_store, _ = process_video_url(
                        url=video_url.strip(),
                        mistral_api_key=api_key.strip(),
                        config=cfg,
                        prefer_subtitles=prefer_subtitles,
                        enable_visual_ocr=enable_visual_ocr,
                        ocr_interval_seconds=ocr_interval,
                        on_progress=lambda msg: st.write(f"• {msg}"),
                    )
                    st.session_state["analysis"] = result
                    st.session_state["chroma_store"] = chroma_store
                    st.session_state["chat_history"] = []
                    st.session_state["video_start_time"] = 0
                    status.update(
                        label="Video indexed and ready for Q&A!",
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    status.update(label="Processing failed", state="error")
                    st.exception(exc)

    analysis: VideoAnalysisResult | None = st.session_state["analysis"]
    if analysis is None:
        st.info(
            "Enter a video URL above and click **Analyze Video** to extract transcripts, "
            "analyze on-screen text, and start asking timestamped questions."
        )
        return

    # Video Player & Metadata Banner
    meta = analysis.metadata
    player_col, info_col = st.columns([1.4, 1])
    with player_col:
        try:
            st.video(meta.url, start_time=int(st.session_state["video_start_time"]))
        except Exception:
            if meta.thumbnail_url:
                st.image(meta.thumbnail_url, use_container_width=True)
    with info_col:
        st.subheader(meta.title)
        st.write(f"**Channel:** {meta.channel}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Duration", format_timestamp(meta.duration_seconds))
        m2.metric("Source", meta.source_type.title())
        m3.metric("RAG Chunks", analysis.chunk_count)
        st.write(f"**Visual OCR Notes:** {len(analysis.visual_notes)} keyframes")
        st.markdown(f"[Open Original Video]({meta.url})")

    st.divider()

    tab_chat, tab_summary, tab_transcript, tab_visual, tab_export = st.tabs(
        [
            "💬 Chat with Video",
            "📝 Summary & Chapters",
            "📜 Transcript Search",
            "🖼️ Visual OCR",
            "📄 Export PDF",
        ]
    )

    with tab_chat:
        st.subheader("Ask Anything About the Video")
        quick_cols = st.columns(3)
        quick_prompts = [
            "What are the main takeaways from this video?",
            "List the key topics with exact timestamps.",
            "Explain the most technical concept discussed.",
        ]
        for idx, q_text in enumerate(quick_prompts):
            if quick_cols[idx].button(q_text, key=f"quick_{idx}", use_container_width=True):
                if not api_key.strip():
                    st.error("Enter your Mistral API Key in the sidebar.")
                else:
                    with st.spinner("Searching ChromaDB & querying Mistral AI..."):
                        _handle_question(q_text, api_key, mistral_model, top_k)
                    st.rerun()

        for msg_idx, msg in enumerate(st.session_state["chat_history"]):
            with st.chat_message(msg.role):
                st.markdown(msg.content)
                if msg.citations:
                    with st.expander(
                        f"⏱️ Referenced Timestamps ({len(msg.citations)} excerpts)"
                    ):
                        for cit_idx, cit in enumerate(msg.citations):
                            ts_range = f"{format_timestamp(cit.start)} - {format_timestamp(cit.end)}"
                            c1, c2 = st.columns([4, 1])
                            c1.markdown(
                                f"**[{ts_range}]** (`{cit.source}`) — "
                                f"[Jump to {format_timestamp(cit.start)}]({cit.timestamp_url})\n\n"
                                f"{cit.text}"
                            )
                            if c2.button(
                                f"▶ {format_timestamp(cit.start)}",
                                key=f"jump_{msg_idx}_{cit_idx}",
                            ):
                                st.session_state["video_start_time"] = int(cit.start)
                                st.rerun()

        user_prompt = st.chat_input("Ask a question or request a topic timestamp...")
        if user_prompt:
            if not api_key.strip():
                st.error("Please enter your Mistral AI API Key in the sidebar.")
            else:
                with st.spinner("Retrieving relevant timestamps & generating answer..."):
                    _handle_question(user_prompt, api_key, mistral_model, top_k)
                st.rerun()

    with tab_summary:
        st.subheader("Complete Video Summary")
        st.markdown(analysis.summary)

        if analysis.topics:
            st.subheader("Topics & Timestamped Chapters")
            for idx, topic in enumerate(analysis.topics):
                ts_label = format_timestamp(topic.timestamp)
                ts_url = build_timestamp_url(meta.url, topic.timestamp)
                t_col1, t_col2 = st.columns([5, 1])
                t_col1.markdown(
                    f"**[{ts_label}]({ts_url}) — {topic.title}**  \n{topic.summary}"
                )
                if t_col2.button(f"▶ {ts_label}", key=f"topic_jump_{idx}"):
                    st.session_state["video_start_time"] = int(topic.timestamp)
                    st.rerun()

    with tab_transcript:
        st.subheader("Full Timestamped Transcript & OCR Log")
        query = st.text_input(
            "Filter transcript by keyword", placeholder="e.g. neural network, pricing..."
        )
        filtered = [
            s
            for s in analysis.segments
            if not query.strip() or query.lower() in s.text.lower()
        ]
        st.caption(f"Showing {len(filtered)} of {len(analysis.segments)} segments")
        for seg in filtered[:300]:
            ts_label = format_timestamp(seg.start)
            ts_url = build_timestamp_url(meta.url, seg.start)
            badge = "🖼️ OCR" if seg.source == "visual_ocr" else f"🎙️ {seg.source}"
            st.markdown(f"**[{ts_label}]({ts_url})** `{badge}` — {seg.text}")

    with tab_visual:
        st.subheader("OpenCV Keyframes & OCR Extraction")
        if not analysis.visual_notes:
            st.info(
                "No on-screen text was detected or Visual OCR analysis was disabled."
            )
        else:
            for note in analysis.visual_notes:
                v1, v2 = st.columns([1, 2])
                with v1:
                    if note.frame_path and Path(note.frame_path).exists():
                        st.image(
                            note.frame_path,
                            caption=f"@ {format_timestamp(note.timestamp)}",
                            use_container_width=True,
                        )
                with v2:
                    ts_url = build_timestamp_url(meta.url, note.timestamp)
                    st.markdown(
                        f"**Timestamp:** [{format_timestamp(note.timestamp)}]({ts_url}) "
                        f"(Confidence: {note.confidence:.0%})"
                    )
                    st.code(note.text, language=None)

    with tab_export:
        st.subheader("Export Study Guide & Q&A Report (ReportLab PDF)")
        st.write(
            "Includes video metadata, full summary, timestamped topic chapters, "
            "all Q&A turns with cited timestamps, and visual OCR highlights."
        )
        pdf_data = export_analysis_to_pdf_bytes(
            analysis, st.session_state["chat_history"]
        )
        st.download_button(
            label="⬇️ Download Complete PDF Report",
            data=pdf_data,
            file_name=f"{meta.video_id}_video_rag_report.pdf",
            mime="application/pdf",
            type="primary",
        )


if __name__ == "__main__":
    main()
