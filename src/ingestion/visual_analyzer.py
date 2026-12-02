"""Visual frame sampling with OpenCV and on-screen text extraction via OCR."""

from __future__ import annotations

import shutil
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

from src.config import FRAMES_DIR, ensure_directories
from src.models import TranscriptSegment, VisualFrameNote
from src.utils import clean_transcript_text


class _OCREngine:
    """Lazy OCR wrapper supporting RapidOCR (built-in ONNX) and Tesseract fallback."""

    def __init__(self) -> None:
        self._backend: str | None = None
        self._rapid_ocr = None
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid_ocr = RapidOCR()
            self._backend = "rapidocr"
            return
        except Exception:
            pass

        if shutil.which("tesseract"):
            self._backend = "tesseract"

    @property
    def backend_name(self) -> str:
        return self._backend or "none"

    def extract_text(self, frame_bgr: np.ndarray) -> tuple[str, float]:
        """Run OCR on an OpenCV BGR image and return (cleaned_text, avg_confidence)."""
        if self._backend == "rapidocr" and self._rapid_ocr is not None:
            result, _ = self._rapid_ocr(frame_bgr)
            if not result:
                return "", 0.0
            lines: list[str] = []
            confs: list[float] = []
            for item in result:
                # item format: [bbox, text, confidence]
                if len(item) >= 3 and float(item[2]) >= 0.45:
                    lines.append(str(item[1]))
                    confs.append(float(item[2]))
            text = clean_transcript_text(" ".join(lines))
            avg_conf = sum(confs) / len(confs) if confs else 0.0
            return text, avg_conf

        if self._backend == "tesseract":
            import pytesseract

            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            raw = pytesseract.image_to_string(gray)
            text = clean_transcript_text(raw)
            return text, (0.75 if text else 0.0)

        return "", 0.0


def _is_similar_text(a: str, b: str, threshold: float = 0.85) -> bool:
    if not a or not b:
        return False
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= threshold


def _frames_differ(prev_gray: np.ndarray | None, curr_gray: np.ndarray) -> bool:
    """Detect whether visual content changed meaningfully since the previous sampled frame."""
    if prev_gray is None:
        return True
    diff = cv2.absdiff(prev_gray, curr_gray)
    mean_change = float(np.mean(diff))
    return mean_change > 4.5


def analyze_video_visuals(
    video_path: Path,
    video_id: str,
    interval_seconds: int = 15,
    max_frames: int = 24,
    save_keyframes: bool = True,
) -> tuple[list[VisualFrameNote], list[TranscriptSegment]]:
    """Sample frames at intervals with OpenCV, run OCR, and return visual notes + segments."""
    ensure_directories()
    ocr = _OCREngine()
    if ocr.backend_name == "none":
        return [], []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], []

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    duration = total_frames / fps if fps > 0 else 0.0

    # Adapt interval if video is very long so we cover the whole video within max_frames.
    effective_interval = max(1, interval_seconds)
    if duration > 0 and (duration / effective_interval) > max_frames:
        effective_interval = max(effective_interval, int(duration / max_frames) + 1)

    frame_dir = FRAMES_DIR / video_id
    if save_keyframes:
        frame_dir.mkdir(parents=True, exist_ok=True)

    notes: list[VisualFrameNote] = []
    segments: list[TranscriptSegment] = []
    prev_gray: np.ndarray | None = None
    last_ocr_text = ""

    step_frames = max(1, int(fps * effective_interval))
    frame_idx = 0

    try:
        while len(notes) < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            timestamp = frame_idx / fps if fps > 0 else 0.0
            gray_small = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)
            )
            if _frames_differ(prev_gray, gray_small):
                prev_gray = gray_small
                text, conf = ocr.extract_text(frame)
                if len(text) >= 12 and not _is_similar_text(text, last_ocr_text):
                    last_ocr_text = text
                    saved_path = ""
                    if save_keyframes:
                        img_file = frame_dir / f"frame_{int(timestamp):05d}.jpg"
                        cv2.imwrite(str(img_file), frame)
                        saved_path = str(img_file)

                    notes.append(
                        VisualFrameNote(
                            timestamp=timestamp,
                            text=text,
                            frame_path=saved_path,
                            confidence=conf,
                        )
                    )
                    segments.append(
                        TranscriptSegment(
                            start=timestamp,
                            end=timestamp + effective_interval,
                            text=f"[On-screen text] {text}",
                            source="visual_ocr",
                        )
                    )

            frame_idx += step_frames
            if total_frames > 0 and frame_idx >= total_frames:
                break
    finally:
        cap.release()

    return notes, segments
