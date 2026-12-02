"""Video metadata, subtitle extraction, and media download using yt-dlp."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

import yt_dlp

from src.config import DOWNLOADS_DIR, ensure_directories, resolve_ffmpeg_binary
from src.models import TranscriptSegment, VideoMetadata
from src.utils import clean_transcript_text, parse_timestamp_to_seconds

_TIMESTAMP_LINE_RE = re.compile(
    r"(?P<start>\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
    r"\s*-->\s*"
    r"(?P<end>\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
)


def _base_ydl_opts() -> dict:
    opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    ffmpeg_bin = resolve_ffmpeg_binary()
    if ffmpeg_bin:
        opts["ffmpeg_location"] = ffmpeg_bin
    return opts


def _fallback_video_id(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]


def fetch_video_metadata(url: str) -> VideoMetadata:
    """Fetch video metadata without downloading the media stream."""
    ensure_directories()
    opts = {**_base_ydl_opts(), "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)

    video_id = str(info.get("id") or _fallback_video_id(url))
    return VideoMetadata(
        video_id=video_id,
        url=url,
        title=info.get("title") or "Untitled Video",
        channel=info.get("uploader") or info.get("channel") or "Unknown",
        duration_seconds=float(info.get("duration") or 0.0),
        upload_date=str(info.get("upload_date") or ""),
        description=(info.get("description") or "")[:1500],
        thumbnail_url=info.get("thumbnail") or "",
    )


def _select_subtitle_language(
    subtitles: dict | None,
    auto_captions: dict | None,
    preferred_langs: Iterable[str] = ("en", "en-US", "en-GB", "en-orig"),
) -> tuple[str | None, bool]:
    """Return (language_code, is_automatic) for the best available subtitle track."""
    subtitles = subtitles or {}
    auto_captions = auto_captions or {}

    for lang in preferred_langs:
        if lang in subtitles:
            return lang, False
    for lang in subtitles:
        if lang.startswith("en"):
            return lang, False
    for lang in preferred_langs:
        if lang in auto_captions:
            return lang, True
    for lang in auto_captions:
        if lang.startswith("en"):
            return lang, True
    if subtitles:
        return next(iter(subtitles.keys())), False
    if auto_captions:
        return next(iter(auto_captions.keys())), True
    return None, False


def parse_subtitle_file(subtitle_path: Path) -> list[TranscriptSegment]:
    """Parse a VTT or SRT subtitle file into deduplicated timestamped segments."""
    raw = subtitle_path.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    segments: list[TranscriptSegment] = []

    i = 0
    while i < len(lines):
        match = _TIMESTAMP_LINE_RE.search(lines[i])
        if not match:
            i += 1
            continue

        start = parse_timestamp_to_seconds(match.group("start"))
        end = parse_timestamp_to_seconds(match.group("end"))
        i += 1

        cue_lines: list[str] = []
        while i < len(lines) and lines[i].strip() != "":
            if _TIMESTAMP_LINE_RE.search(lines[i]):
                break
            cue_lines.append(lines[i])
            i += 1

        text = clean_transcript_text(" ".join(cue_lines))
        if not text:
            continue

        # YouTube auto-captions often repeat the previous cue's trailing line.
        if segments:
            prev = segments[-1]
            if text == prev.text:
                prev.end = max(prev.end, end)
                continue
            if prev.text in text and len(text) > len(prev.text):
                stripped = text.replace(prev.text, "", 1).strip()
                if stripped:
                    text = stripped

        segments.append(
            TranscriptSegment(
                start=start,
                end=max(start, end),
                text=text,
                source="subtitles",
            )
        )

    return segments


def extract_subtitles(
    url: str,
    video_id: str,
    output_dir: Path | None = None,
) -> list[TranscriptSegment]:
    """Try extracting subtitles via yt-dlp. Returns empty list if unavailable."""
    ensure_directories()
    target_dir = (output_dir or DOWNLOADS_DIR) / video_id
    target_dir.mkdir(parents=True, exist_ok=True)

    probe_opts = {**_base_ydl_opts(), "skip_download": True}
    with yt_dlp.YoutubeDL(probe_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    lang, is_auto = _select_subtitle_language(
        info.get("subtitles"), info.get("automatic_captions")
    )
    if not lang:
        return []

    sub_opts = {
        **_base_ydl_opts(),
        "skip_download": True,
        "writesubtitles": not is_auto,
        "writeautomaticsub": is_auto,
        "subtitleslangs": [lang],
        "subtitlesformat": "vtt/srt/best",
        "outtmpl": str(target_dir / "%(id)s.%(ext)s"),
    }
    with yt_dlp.YoutubeDL(sub_opts) as ydl:
        ydl.download([url])

    subtitle_files = sorted(
        list(target_dir.glob("*.vtt")) + list(target_dir.glob("*.srt"))
    )
    if not subtitle_files:
        return []

    return parse_subtitle_file(subtitle_files[0])


def download_audio_track(
    url: str, video_id: str, output_dir: Path | None = None
) -> Path:
    """Download the best available audio stream for Whisper transcription."""
    ensure_directories()
    target_dir = (output_dir or DOWNLOADS_DIR) / video_id
    target_dir.mkdir(parents=True, exist_ok=True)

    out_tmpl = str(target_dir / "audio_source.%(ext)s")
    opts = {
        **_base_ydl_opts(),
        "format": "bestaudio/best",
        "outtmpl": out_tmpl,
        "overwrites": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    candidates = [
        p
        for p in target_dir.glob("audio_source.*")
        if p.suffix.lower() not in {".part", ".ytdl"}
    ]
    if not candidates:
        raise FileNotFoundError(f"Audio download failed for {url}")
    return candidates[0]


def download_video_file(
    url: str, video_id: str, output_dir: Path | None = None
) -> Path:
    """Download a lightweight MP4 (<=720p) for OpenCV visual frame analysis."""
    ensure_directories()
    target_dir = (output_dir or DOWNLOADS_DIR) / video_id
    target_dir.mkdir(parents=True, exist_ok=True)

    out_tmpl = str(target_dir / "video_source.%(ext)s")
    opts = {
        **_base_ydl_opts(),
        "format": "best[ext=mp4][height<=720]/best[height<=720]/best",
        "outtmpl": out_tmpl,
        "overwrites": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    candidates = [
        p
        for p in target_dir.glob("video_source.*")
        if p.suffix.lower() not in {".part", ".ytdl", ".vtt", ".srt"}
    ]
    if not candidates:
        raise FileNotFoundError(f"Video download failed for {url}")
    return candidates[0]
