"""Audio extraction with FFmpeg and speech recognition with Faster-Whisper."""

from __future__ import annotations

import subprocess
from pathlib import Path

from src.config import resolve_ffmpeg_binary
from src.models import TranscriptSegment
from src.utils import clean_transcript_text


def extract_audio_wav(
    media_path: Path,
    output_wav_path: Path | None = None,
    sample_rate: int = 16000,
) -> Path:
    """Extract a 16kHz mono PCM WAV file from audio/video media using FFmpeg."""
    ffmpeg_bin = resolve_ffmpeg_binary()
    if not ffmpeg_bin:
        raise RuntimeError(
            "FFmpeg binary not found. Install FFmpeg or `imageio-ffmpeg`."
        )

    target_wav = output_wav_path or media_path.with_suffix(".wav")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(target_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not target_wav.exists():
        raise RuntimeError(f"FFmpeg audio extraction failed: {proc.stderr.strip()}")
    return target_wav


def _detect_whisper_device() -> tuple[str, str]:
    """Select CUDA float16 if available, otherwise CPU int8."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def transcribe_with_faster_whisper(
    audio_path: Path,
    model_size: str = "base",
    language: str | None = None,
) -> list[TranscriptSegment]:
    """Transcribe an audio file into timestamped segments using Faster-Whisper."""
    from faster_whisper import WhisperModel

    device, compute_type = _detect_whisper_device()
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    raw_segments, _info = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=True,
        beam_size=5,
    )

    segments: list[TranscriptSegment] = []
    for seg in raw_segments:
        text = clean_transcript_text(seg.text)
        if text:
            segments.append(
                TranscriptSegment(
                    start=float(seg.start),
                    end=float(seg.end),
                    text=text,
                    source="whisper",
                )
            )
    return segments
