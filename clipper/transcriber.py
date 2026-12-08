"""Whisper word-level transcription and pause-snapped cut boundaries."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, Any] = {}


@dataclass
class WordTiming:
    word: str
    start: float
    end: float


def _has_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def get_whisper_model(cfg: dict[str, Any]):
    """Load and cache faster-whisper model (large-v3 on CUDA GPU, large-v3-turbo on CPU)."""
    from faster_whisper import WhisperModel

    use_cuda = _has_cuda()
    w_cfg = cfg["whisper"]
    model_name = w_cfg["model_gpu"] if use_cuda else w_cfg["model_cpu"]
    device = "cuda" if use_cuda else "cpu"
    compute_type = "float16" if use_cuda else "int8"

    cache_key = f"{model_name}:{device}:{compute_type}"
    if cache_key not in _MODEL_CACHE:
        logger.info("Loading Whisper model %s on %s (%s)...", model_name, device, compute_type)
        _MODEL_CACHE[cache_key] = WhisperModel(
            model_name, device=device, compute_type=compute_type
        )
    return _MODEL_CACHE[cache_key]


def transcribe_words(audio_or_video_path: Path, cfg: dict[str, Any]) -> list[WordTiming]:
    """Return word-level timings for the given clip."""
    model = get_whisper_model(cfg)
    segments, _ = model.transcribe(
        str(audio_or_video_path),
        word_timestamps=True,
        vad_filter=True,
    )
    words: list[WordTiming] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            text = w.word.strip()
            if text:
                words.append(WordTiming(word=text, start=float(w.start), end=float(w.end)))
    return words


def snap_to_pauses(
    words: list[WordTiming],
    clip_duration: float,
    min_pause_sec: float = 0.25,
) -> tuple[float, float]:
    """Find safe start/end trim offsets inside the clip so cuts land on pauses, never mid-word."""
    if not words:
        return 0.0, clip_duration

    # Find first pause >= min_pause_sec near the start (within first 8s)
    start_offset = 0.0
    if words[0].start >= min_pause_sec:
        start_offset = max(0.0, words[0].start - 0.1)
    else:
        for i in range(len(words) - 1):
            if words[i].start > 8.0:
                break
            gap = words[i + 1].start - words[i].end
            if gap >= min_pause_sec:
                start_offset = words[i].end + min(0.1, gap * 0.4)
                break

    # Find last pause >= min_pause_sec near the end (within last 8s)
    end_offset = clip_duration
    if (clip_duration - words[-1].end) >= min_pause_sec:
        end_offset = min(clip_duration, words[-1].end + 0.15)
    else:
        for i in range(len(words) - 1, 0, -1):
            if (clip_duration - words[i].end) > 8.0:
                break
            gap = words[i].start - words[i - 1].end
            if gap >= min_pause_sec:
                end_offset = words[i - 1].end + min(0.15, gap * 0.4)
                break

    if end_offset <= start_offset + 5.0:
        return 0.0, clip_duration
    return round(start_offset, 2), round(end_offset, 2)
