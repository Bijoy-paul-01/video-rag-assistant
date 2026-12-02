from unittest.mock import MagicMock, patch

from langchain_core.embeddings import FakeEmbeddings

from src.models import ChatMessage, TranscriptSegment, VideoMetadata
from src.rag.assistant import VideoRAGAssistant, _parse_summary_and_topics
from src.rag.vector_store import VideoVectorStore, build_timestamped_documents


def test_parse_summary_and_topics():
    raw = """### SUMMARY
**Overview**: A concise walkthrough of RAG.

### TOPICS_JSON
```json
[
  {"timestamp": "00:15", "title": "Embeddings", "summary": "Explains Hugging Face embeddings."},
  {"timestamp": "02:30", "title": "ChromaDB", "summary": "Shows vector indexing."}
]
```"""
    summary, topics = _parse_summary_and_topics(raw)
    assert "Overview" in summary
    assert len(topics) == 2
    assert topics[0].timestamp == 15.0
    assert topics[1].timestamp == 150.0
    assert topics[1].title == "ChromaDB"


def test_chroma_indexing_and_mocked_mistral_qa(tmp_path):
    meta = VideoMetadata(
        video_id="test_rag_vid",
        url="https://www.youtube.com/watch?v=test_rag_vid",
        title="RAG Architecture",
    )
    segments = [
        TranscriptSegment(
            start=10.0,
            end=25.0,
            text="We embed chunks with Hugging Face and store them in ChromaDB.",
            source="subtitles",
        ),
        TranscriptSegment(
            start=45.0,
            end=65.0,
            text="Mistral AI generates answers grounded with timestamps.",
            source="subtitles",
        ),
    ]
    docs = build_timestamped_documents(segments, meta, window_seconds=30)

    with patch("src.rag.vector_store.HuggingFaceEmbeddings", return_value=FakeEmbeddings(size=32)):
        store_mgr = VideoVectorStore(persist_directory=tmp_path / "chroma")
        chroma_store, coll_name = store_mgr.index_documents(meta.video_id, docs)

    assert coll_name == "video_test_rag_vid"

    with patch("src.rag.assistant.ChatMistralAI") as mock_llm_cls:
        mock_llm = MagicMock()
        # LangChain runnable pipe invokes the model callable or .invoke
        mock_llm.return_value = "ChromaDB stores embeddings at [00:10] and Mistral AI answers at [00:45]."
        mock_llm_cls.return_value = mock_llm

        assistant = VideoRAGAssistant(mistral_api_key="test-key")
        answer, citations = assistant.answer_question(
            question="How are embeddings stored?",
            vector_store=chroma_store,
            metadata=meta,
            chat_history=[ChatMessage(role="user", content="Hi")],
            top_k=2,
        )

    assert "[00:10]" in answer
    assert len(citations) == 2
    assert citations[0].start <= citations[1].start
