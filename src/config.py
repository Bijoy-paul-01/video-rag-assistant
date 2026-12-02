"""Configuration settings and runtime dependency discovery."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOWNLOADS_DIR = DATA_DIR / "downloads"
FRAMES_DIR = DATA_DIR / "frames"
CHROMA_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma_db")))


def ensure_directories() -> None:
    """Create runtime data directories if they do not exist."""
    for path in (DATA_DIR, DOWNLOADS_DIR, FRAMES_DIR, CHROMA_DIR):
        path.mkdir(parents=True, exist_ok=True)


def resolve_ffmpeg_binary() -> str | None:
    """Return path to an available ffmpeg executable (PATH or imageio-ffmpeg)."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


@dataclass(frozen=True)
class AppConfig:
    """Application-level configuration."""

    mistral_api_key: str = os.getenv("MISTRAL_API_KEY", "")
    mistral_model: str = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
    hf_embedding_model: str = os.getenv(
        "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    whisper_model_size: str = os.getenv("WHISPER_MODEL_SIZE", "base")
    chunk_window_seconds: int = 45
    chunk_overlap_segments: int = 1
    ocr_sample_interval_seconds: int = 15
    max_ocr_frames: int = 24
