from pathlib import Path

import cv2
import numpy as np

from src.ingestion.visual_analyzer import analyze_video_visuals


def test_opencv_visual_ocr_on_synthetic_video(tmp_path: Path):
    video_path = tmp_path / "slides.mp4"
    width, height = 640, 360
    fps = 10.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    try:
        # 2 seconds (20 frames) of slide 1
        frame1 = np.full((height, width, 3), 255, dtype=np.uint8)
        cv2.putText(
            frame1,
            "VECTOR DATABASE ARCHITECTURE",
            (40, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2,
        )
        for _ in range(20):
            writer.write(frame1)
    finally:
        writer.release()

    notes, segments = analyze_video_visuals(
        video_path=video_path,
        video_id="synthetic_test",
        interval_seconds=1,
        max_frames=3,
        save_keyframes=False,
    )
    # RapidOCR should extract the slide text cleanly from the synthetic frame.
    assert len(notes) >= 1
    assert len(segments) == len(notes)
    combined = " ".join(n.text.upper() for n in notes)
    assert "VECTOR" in combined or "DATABASE" in combined
