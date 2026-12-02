"""Timestamp formatting, URL deep-linking, and text normalization helpers."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_timestamp_to_seconds(ts_str: str) -> float:
    """Parse 'HH:MM:SS(.ms)' or 'MM:SS(.ms)' into seconds."""
    cleaned = ts_str.strip().replace(",", ".")
    parts = cleaned.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return float(cleaned)


def build_timestamp_url(base_url: str, seconds: float) -> str:
    """Create a clickable timestamp URL for YouTube or generic video URLs."""
    sec = max(0, int(seconds))
    parsed = urlparse(base_url)
    host = parsed.netloc.lower()

    if "youtube.com" in host or "youtu.be" in host:
        query = parse_qs(parsed.query)
        query["t"] = [f"{sec}s"]
        new_query = urlencode(query, doseq=True)
        return urlunparse(parsed._replace(query=new_query))

    if "vimeo.com" in host:
        return f"{base_url.split('#')[0]}#t={sec}s"

    separator = "&" if parsed.query else "?"
    return f"{base_url.split('#')[0]}{separator}t={sec}"


def sanitize_collection_name(video_id: str) -> str:
    """Produce a valid ChromaDB collection name (3-63 chars, [a-zA-Z0-9_-])."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", video_id).strip("_-")
    if len(cleaned) < 3:
        cleaned = f"vid_{cleaned}_rag"
    return f"video_{cleaned}"[:60]


def clean_transcript_text(text: str) -> str:
    """Normalize whitespace and strip HTML/VTT cue tags."""
    without_tags = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", without_tags).strip()
