from src.utils import (
    build_timestamp_url,
    clean_transcript_text,
    format_timestamp,
    parse_timestamp_to_seconds,
    sanitize_collection_name,
)


def test_format_and_parse_timestamp():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65) == "01:05"
    assert format_timestamp(3661) == "01:01:01"

    assert parse_timestamp_to_seconds("01:05.500") == 65.5
    assert parse_timestamp_to_seconds("01:01:01,250") == 3661.25


def test_build_timestamp_url():
    yt = build_timestamp_url("https://www.youtube.com/watch?v=abc123", 125)
    assert "t=125s" in yt
    assert "v=abc123" in yt

    vimeo = build_timestamp_url("https://vimeo.com/123456", 45)
    assert vimeo == "https://vimeo.com/123456#t=45s"

    generic = build_timestamp_url("https://example.com/video.mp4", 30)
    assert generic == "https://example.com/video.mp4?t=30"


def test_sanitize_collection_name_and_clean_text():
    name = sanitize_collection_name("yt:abc/123?!")
    assert name.startswith("video_")
    assert "/" not in name and "?" not in name

    cleaned = clean_transcript_text("<c>Hello</c>  world\n\n<b>test</b>")
    assert cleaned == "Hello world test"
