"""Automatic facecam box detector using OpenCV YuNet (MIT, 230 KB)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"


def _video_info(video_path: Path) -> tuple[float, int, int]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height:format=duration",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True, timeout=20).strip().splitlines()
    w, h = [int(x) for x in out[0].split(",")]
    dur = float(out[1]) if len(out) > 1 else 0.0
    return dur, w, h


def auto_detect_facecam(video_path: Path, n_frames: int = 10) -> list[int]:
    """Detect a persistent corner facecam and return [x, y, w, h] in source pixels, or [0,0,0,0]."""
    if not MODEL_PATH.exists():
        return [0, 0, 0, 0]

    dur, src_w, src_h = _video_info(video_path)
    if dur <= 0 or src_w <= 0 or src_h <= 0:
        return [0, 0, 0, 0]

    bw, bh = 640, 360
    detector = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (bw, bh), 0.55, 0.3, 10)
    lo, hi = dur * 0.08, dur * 0.92
    times = [lo + (hi - lo) * i / max(1, n_frames - 1) for i in range(n_frames)]

    detections: list[list[tuple[float, float, float, float]]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, t in enumerate(times):
            img_path = Path(tmpdir) / f"f{i}.jpg"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{t:.2f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={bw}:{bh}",
                    str(img_path),
                ],
                capture_output=True,
                timeout=30,
            )
            if not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            _, faces = detector.detect(img)
            frame_faces = []
            if faces is not None:
                for f in faces:
                    fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                    cx, cy = fx + fw / 2, fy + fh / 2
                    # Prefer faces in outer regions (corners/edges) rather than dead-center NPCs
                    if (cx < bw * 0.42 or cx > bw * 0.58) or (cy < bh * 0.42 or cy > bh * 0.58):
                        frame_faces.append((fx, fy, fw, fh))
            detections.append(frame_faces)

    if len(detections) < 4:
        return [0, 0, 0, 0]

    best_score = 0
    best_box = None
    for group in detections:
        for cand in group:
            cx, cy = cand[0] + cand[2] / 2, cand[1] + cand[3] / 2
            matches = sum(
                1
                for g in detections
                if any(
                    abs((q[0] + q[2] / 2) - cx) < cand[2] * 0.6
                    and abs((q[1] + q[3] / 2) - cy) < cand[3] * 0.6
                    for q in g
                )
            )
            if matches > best_score:
                best_score = matches
                best_box = cand

    if best_box is None or best_score < max(3, int(len(detections) * 0.5)):
        return [0, 0, 0, 0]

    fx, fy, fw, fh = best_box
    box_w = fw * 2.8
    box_h = fh * 3.0
    x0 = max(0.0, min(fx + fw / 2 - box_w / 2, bw - box_w))
    y0 = max(0.0, min(fy + fh / 2 - box_h * 0.42, bh - box_h))

    sx = src_w / bw
    sy = src_h / bh
    return [
        int(round(x0 * sx)),
        int(round(y0 * sy)),
        int(round(box_w * sx)),
        int(round(box_h * sy)),
    ]
