"""Gemini audio understanding: Roman Hinglish captions, speaker filter, title & 1-10 score."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clipper.config import get_gemini_api_key
from clipper.transcriber import WordTiming

logger = logging.getLogger(__name__)


@dataclass
class ClipAnalysis:
    title: str
    hook: str
    hashtags: list[str]
    mood: str
    score: int
    reason: str
    captions: list[dict[str, Any]]  # [{"text": str, "start": float, "end": float, "speaker": str}]


def _extract_mp3(video_path: Path, out_mp3: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        str(out_mp3),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def _build_prompt(cfg: dict[str, Any], words: list[WordTiming]) -> str:
    game = cfg["project"]["game"]
    language = cfg["project"]["language"]
    channel_url = cfg["gemini"].get("channel_url", "")
    region = cfg["gemini"].get("reference_region", "Hindi")
    word_json = json.dumps(
        [{"w": w.word, "s": round(w.start, 2), "e": round(w.end, 2)} for w in words],
        ensure_ascii=False,
    )

    channel_note = (
        f"Match the vibe and style of Shorts on this channel: {channel_url}. "
        if channel_url
        else ""
    )

    return f"""Listen carefully to the attached audio clip from a {game} stream.
Language spoken by the streamer: {language}.
{channel_note}
Here are the Whisper word timings (seconds) for reference:
{word_json}

Return ONLY valid JSON with this exact schema:
{{
  "title": "Short punchy YouTube Shorts title (always mention {game}, never guess another game)",
  "hook": "3-5 WORD ALL-CAPS OPENING HOOK BANNER",
  "hashtags": ["#Shorts", "#GTA6", "..."],
  "mood": "funny | hype | fail | shock | wholesome",
  "score": 1,
  "reason": "One sentence explaining why this score",
  "captions": [
    {{"word": "Arre", "start": 0.50, "end": 0.72, "speaker": "me"}}
  ]
}}

Rules:
1. Captions MUST be in Roman {language} letters (never Devanagari). Match timestamps to the Whisper word timings.
2. Identify who is speaking on each word: "me", "friend", or "game_character".
   DROP all "game_character" lines completely from the captions list!
3. Score 1 to 10 means: "Will this work on YouTube Shorts today for {game} in {region}?"
   Normal driving, a tiny shout, or chat just talking without a real moment = score 1 to 4.
   Funny fail, insane stunt, big reaction with context = score 6 to 10.
4. Always use "{game}" in the title if a game is named, never guess another title like GTA 5.
"""


def analyze_clip_with_gemini(
    video_path: Path,
    words: list[WordTiming],
    cfg: dict[str, Any],
) -> ClipAnalysis:
    """Send clip audio to Gemini Flash with retry backoff on rate limits."""
    from google import genai
    from google.genai import types

    api_key = get_gemini_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to .env or Kaggle Secrets before running."
        )

    client = genai.Client(api_key=api_key)
    model_name = cfg["gemini"].get("model", "gemini-2.5-flash")
    delays = [int(m) * 60 for m in cfg["gemini"].get("retry_delays_min", [3, 6, 12, 20, 30])]
    prompt = _build_prompt(cfg, words)

    with tempfile.TemporaryDirectory() as tmpdir:
        mp3_path = Path(tmpdir) / "clip_audio.mp3"
        _extract_mp3(video_path, mp3_path)
        audio_bytes = mp3_path.read_bytes()

        last_err: Exception | None = None
        for attempt in range(len(delays) + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.4,
                    ),
                )
                raw = json.loads(response.text)
                captions = [
                    c
                    for c in raw.get("captions", [])
                    if c.get("speaker", "me") != "game_character" and c.get("word")
                ]
                return ClipAnalysis(
                    title=str(raw.get("title", f"{cfg['project']['game']} Moment!")),
                    hook=str(raw.get("hook", "")).strip(),
                    hashtags=[str(h) for h in raw.get("hashtags", ["#Shorts", "#GTA6"])],
                    mood=str(raw.get("mood", "hype")),
                    score=max(1, min(10, int(raw.get("score", 5)))),
                    reason=str(raw.get("reason", "")),
                    captions=captions,
                )
            except Exception as exc:
                last_err = exc
                err_str = str(exc).lower()
                is_quota = "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str
                if is_quota and attempt < len(delays):
                    wait_sec = delays[attempt]
                    logger.warning(
                        "Gemini busy/rate-limited (attempt %d). Waiting %d min before retry...",
                        attempt + 1,
                        wait_sec // 60,
                    )
                    time.sleep(wait_sec)
                    continue
                raise

        raise RuntimeError(f"Gemini failed after retries: {last_err}")
