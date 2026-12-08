"""Offline/Cloud moment detection for recorded streams and YouTube VODs (no OBS needed)."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Moment:
    timestamp: float
    score_boost: float
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


def _extract_audio_pcm(video_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode audio stream to mono float32 PCM using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def detect_shout_moments(video_path: Path, cfg: dict[str, Any]) -> list[Moment]:
    """Detect moments where voice loudness exceeds the 3-minute speaking baseline."""
    triggers = cfg["triggers"]
    shout_delta = float(triggers.get("shout_db_above_normal", 13.0))
    shout_floor = float(triggers.get("shout_floor_db", -13.0))
    talking_floor = float(triggers.get("talking_floor_db", -30.0))

    sr = 16000
    samples = _extract_audio_pcm(video_path, sample_rate=sr)
    if samples.size < sr:
        return []

    # Compute 1-second RMS dBFS blocks so single-frame spikes don't false-trigger
    n_secs = len(samples) // sr
    blocks = samples[: n_secs * sr].reshape(n_secs, sr)
    rms = np.sqrt(np.mean(blocks**2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)

    moments: list[Moment] = []
    window_sec = 180  # 3-minute rolling speaking baseline

    for sec in range(n_secs):
        start_idx = max(0, sec - window_sec)
        recent = db[start_idx:sec]
        speaking = recent[recent > talking_floor]
        baseline = float(np.median(speaking)) if speaking.size >= 5 else -26.0

        level = float(db[sec])
        if level >= shout_floor and (level - baseline) >= shout_delta:
            moments.append(
                Moment(
                    timestamp=float(sec),
                    score_boost=1.0,
                    reasons=["shout"],
                    details={"db": round(level, 1), "baseline_db": round(baseline, 1)},
                )
            )
            logger.info(
                "Shout trigger at %.1fs (level=%.1f dB, baseline=%.1f dB)",
                sec,
                level,
                baseline,
            )
    return moments


def detect_chat_moments(youtube_url: str, cfg: dict[str, Any]) -> list[Moment]:
    """Analyze YouTube VOD chat replay for message spikes and hype words."""
    try:
        from chat_downloader import ChatDownloader
    except ImportError:
        logger.warning("chat-downloader not installed; skipping chat replay detection.")
        return []

    triggers = cfg["triggers"]
    bucket_sec = int(triggers.get("chat_bucket_sec", 10))
    multiplier = float(triggers.get("chat_multiplier", 2.5))
    min_msgs = int(triggers.get("chat_min_messages", 5))
    warmup_sec = float(triggers.get("chat_warmup_sec", 300))
    delay_sec = float(triggers.get("chat_delay_sec", 12.0))
    hype_words = [w.lower() for w in triggers.get("hype_words", ["clip", "lol", "omg"])]
    hype_min = int(triggers.get("hype_min_matches", 4))

    buckets: dict[int, list[str]] = {}
    try:
        chat = ChatDownloader().get_chat(youtube_url)
        for msg in chat:
            t = msg.get("time_in_seconds")
            if t is None or t < 0:
                continue
            b_idx = int(t // bucket_sec)
            buckets.setdefault(b_idx, []).append((msg.get("message") or "").lower())
    except Exception as exc:
        logger.warning("Could not fetch chat replay (%s); continuing with audio only.", exc)
        return []

    if not buckets:
        return []

    max_b = max(buckets.keys())
    window_buckets = max(1, 180 // bucket_sec)
    moments: list[Moment] = []

    for b in range(max_b + 1):
        t_sec = b * bucket_sec
        if t_sec < warmup_sec:
            continue

        msgs = buckets.get(b, [])
        count = len(msgs)
        if count == 0:
            continue

        hist = [len(buckets.get(i, [])) for i in range(max(0, b - window_buckets), b)]
        median_count = float(np.median(hist)) if hist else 1.0
        median_count = max(median_count, 1.0)

        reasons: list[str] = []
        if count >= min_msgs and count >= multiplier * median_count:
            reasons.append("chat_spike")

        hype_hits = sum(
            1 for m in msgs if any(w in m for w in hype_words) or "😂" in m or "🤣" in m
        )
        if hype_hits >= hype_min and hype_hits >= (count / 3.0):
            reasons.append("hype_words")

        if reasons:
            moment_time = max(0.0, float(t_sec) - delay_sec)
            moments.append(
                Moment(
                    timestamp=moment_time,
                    score_boost=1.2 * len(reasons),
                    reasons=reasons,
                    details={"chat_count": count, "median": round(median_count, 1)},
                )
            )
    return moments


def merge_moments(moments: list[Moment], cooldown_sec: float = 40.0) -> list[Moment]:
    """Merge nearby triggers within cooldown_sec into a single higher-priority moment."""
    if not moments:
        return []
    ordered = sorted(moments, key=lambda m: m.timestamp)
    merged: list[Moment] = [ordered[0]]

    for m in ordered[1:]:
        prev = merged[-1]
        if (m.timestamp - prev.timestamp) <= cooldown_sec:
            prev.score_boost += m.score_boost
            for r in m.reasons:
                if r not in prev.reasons:
                    prev.reasons.append(r)
            prev.details.update(m.details)
        else:
            merged.append(m)
    return merged


def detect_all_moments(
    video_path: Path, cfg: dict[str, Any], youtube_url: str | None = None
) -> list[Moment]:
    """Run all cloud/offline triggers and return merged moments sorted by priority."""
    cooldown = float(cfg["triggers"].get("cooldown_sec", 40.0))
    moments = detect_shout_moments(video_path, cfg)
    if youtube_url:
        moments.extend(detect_chat_moments(youtube_url, cfg))
    return merge_moments(moments, cooldown_sec=cooldown)
