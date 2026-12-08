"""End-to-end recorded VOD / file clipping pipeline."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from clipper.config import CLIPS_DIR, RAW_DIR, ensure_dirs, load_config
from clipper.excite import score_excitement
from clipper.renderer import render_short
from clipper.transcriber import snap_to_pauses, transcribe_words
from clipper.understand import analyze_clip_with_gemini
from clipper.watcher import Moment, detect_all_moments

logger = logging.getLogger(__name__)


def download_vod_if_url(source: str) -> tuple[Path, str | None]:
    """If source is a URL, download it with yt-dlp into data/raw; otherwise return local Path."""
    ensure_dirs()
    s = source.strip()
    if s.startswith("http://") or s.startswith("https://"):
        out_tmpl = str(RAW_DIR / "vod_%(id)s.%(ext)s")
        cmd = [
            "yt-dlp",
            "-f",
            "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "--merge-output-format",
            "mp4",
            "-o",
            out_tmpl,
            "--print",
            "after_move:filepath",
            s,
        ]
        out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
        return Path(out), s
    path = Path(s)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    return path, None


def get_video_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    return float(subprocess.check_output(cmd, text=True).strip())


def cut_raw_segment(video_path: Path, start: float, end: float, out_path: Path) -> Path:
    """Extract a raw segment from the full video without full re-encode when possible."""
    duration = max(1.0, end - start)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.2f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        str(out_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_path


def process_single_moment(
    video_path: Path,
    moment: Moment,
    cfg: dict[str, Any],
    clip_id: str,
    full_stream_url: str = "",
) -> dict[str, Any]:
    """Process one moment: cut raw -> Whisper -> pause snap -> Gemini -> render -> save metadata."""
    ensure_dirs()
    total_dur = get_video_duration(video_path)
    before = float(cfg["triggers"].get("clip_before_sec", 38.0))
    after = float(cfg["triggers"].get("clip_after_sec", 14.0))

    raw_start = max(0.0, moment.timestamp - before)
    raw_end = min(total_dur, moment.timestamp + after)
    raw_path = RAW_DIR / f"{clip_id}_raw.mp4"
    cut_raw_segment(video_path, raw_start, raw_end, raw_path)

    words = transcribe_words(raw_path, cfg)
    pause_min = float(cfg["whisper"].get("pause_min_sec", 0.25))
    snap_start, snap_end = snap_to_pauses(words, raw_end - raw_start, min_pause_sec=pause_min)

    if snap_start > 0.2 or snap_end < (raw_end - raw_start - 0.2):
        trimmed_raw = RAW_DIR / f"{clip_id}_snapped.mp4"
        cut_raw_segment(raw_path, snap_start, snap_end, trimmed_raw)
        raw_path = trimmed_raw
        words = transcribe_words(raw_path, cfg)

    analysis = analyze_clip_with_gemini(raw_path, words, cfg)
    excite_val = score_excitement(words, max(1.0, snap_end - snap_start))

    out_mp4 = CLIPS_DIR / f"{clip_id}.mp4"
    render_short(
        raw_path,
        out_mp4,
        analysis.captions,
        cfg,
        hook_text=analysis.hook,
    )

    meta = {
        "clip_id": clip_id,
        "video_path": str(out_mp4),
        "raw_path": str(raw_path),
        "timestamp": moment.timestamp,
        "reasons": moment.reasons,
        "title": analysis.title,
        "hook": analysis.hook,
        "hashtags": analysis.hashtags,
        "mood": analysis.mood,
        "score": analysis.score,
        "excite_score": round(excite_val, 2),
        "reason": analysis.reason,
        "captions": analysis.captions,
        "full_stream_url": full_stream_url,
        "created_at": time.time(),
    }
    meta_path = CLIPS_DIR / f"{clip_id}.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def run_pipeline(
    source: str,
    max_clips: int = 10,
    progress_cb: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run full detection and rendering pipeline on a recorded video or YouTube VOD URL."""
    cfg = load_config()
    if progress_cb:
        progress_cb(f"Loading video source: {source}")
    video_path, yt_url = download_vod_if_url(source)

    if progress_cb:
        progress_cb("Detecting shout & chat moments...")
    moments = detect_all_moments(video_path, cfg, youtube_url=yt_url)
    if not moments:
        if progress_cb:
            progress_cb("No automatic moments found. Try lowering shout threshold or use manual timestamps.")
        return []

    moments = sorted(moments, key=lambda m: m.score_boost, reverse=True)[:max_clips]
    results: list[dict[str, Any]] = []

    for idx, m in enumerate(moments, start=1):
        clip_id = f"clip_{int(time.time())}_{idx:02d}"
        if progress_cb:
            progress_cb(
                f"[{idx}/{len(moments)}] Processing moment at {m.timestamp:.1f}s ({', '.join(m.reasons)})..."
            )
        try:
            meta = process_single_moment(
                video_path, m, cfg, clip_id, full_stream_url=yt_url or ""
            )
            results.append(meta)
            if progress_cb:
                progress_cb(
                    f"[{idx}/{len(moments)}] Done: {meta['title']} (Score: {meta['score']}/10)"
                )
        except Exception as exc:
            logger.exception("Failed on moment %s", idx)
            if progress_cb:
                progress_cb(f"[{idx}/{len(moments)}] Error: {exc}")

    return results
