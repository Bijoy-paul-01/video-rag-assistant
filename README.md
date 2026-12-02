# AI-Powered Video RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) web application that turns any video URL into an interactive, searchable knowledge base with timestamped Q&A, automatic summarization, visual on-screen OCR analysis, and PDF report export.

## Tech Stack

| Component | Technology |
|---|---|
| Programming | Python 3.10+ |
| Video URL & Subtitle Extraction | `yt-dlp` |
| Audio Extraction | `FFmpeg` (system or `imageio-ffmpeg`) |
| Speech Recognition | `Faster-Whisper` |
| Visual Analysis | `OpenCV` + OCR (`RapidOCR` / `pytesseract`) |
| LLM | `Mistral AI` (`langchain-mistralai`) |
| RAG Framework | `LangChain` |
| Embeddings | `Hugging Face` (`sentence-transformers/all-MiniLM-L6-v2`) |
| Vector Database | `ChromaDB` |
| Interface | `Streamlit` |
| Export | `ReportLab` |

## Setup & Run

1. Create and activate a virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Configure your Mistral AI API key in `.env` (copy from `.env.example`) or enter it directly in the Streamlit sidebar:
   ```env
   MISTRAL_API_KEY=your_mistral_api_key_here
   ```
3. Launch the Streamlit app:
   ```powershell
   streamlit run app.py
   ```

## Run Tests

```powershell
pytest -v
```
