"""FFmpeg 9:16 vertical renderer with facecam split, highlighted captions, and -14 LUFS."""

from __future__ import annotations

import logging
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from clipper.config import LOOK_PRESETS

logger = logging.getLogger(__name__)

SWEAR_WORDS = {
    "fuck",
    "fucking",
    "shit",
    "bitch",
    "asshole",
    "bastard",
    "mc",
    "bc",
    "bhosdike",
    "madarchod",
    "behenchod",
    "chutiya",
    "gandu",
    "laude",
}


def _censor_word(word: str, enabled: bool) -> str:
    if not enabled:
        return word
    clean = re.sub(r"[^a-zA-Z]", "", word).lower()
    if clean in SWEAR_WORDS and len(word) >= 2:
        return word[0] + "*" * (len(word) - 1)
    return word


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(
    captions: list[dict[str, Any]],
    look: dict[str, Any],
    cfg: dict[str, Any],
    out_ass: Path,
    hook_text: str = "",
) -> None:
    """Generate ASS subtitle file with 2-3 words at a time, active word highlighted, plus optional hook."""
    render_cfg = cfg["render"]
    w = int(render_cfg["width"])
    h = int(render_cfg["height"])
    swear_filter = bool(render_cfg.get("swear_filter", True))
    watermark = cfg["project"].get("watermark", "").strip()
    game_name = cfg["project"].get("game", "GTA 6")
    show_game_tag = bool(render_cfg.get("show_game_tag", True))
    game_tag_sec = float(render_cfg.get("game_tag_sec", 2.0))
    hook_dur = float(render_cfg.get("hook_duration_sec", 4.5))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{look['font_name']},{look['font_size']},{look['primary_color']},{look['highlight_color']},{look['outline_color']},&H80000000,-1,0,0,0,100,100,0,0,1,5,2,5,80,80,0,1
Style: Tag,Arial Black,40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,8,40,40,150,1
Style: Hook,Arial Black,62,&H00FFFFFF,&H00FFFFFF,&H00000000,&HB0000000,-1,0,0,0,100,100,0,0,3,14,0,8,60,60,210,1
Style: Watermark,Arial,32,&H80FFFFFF,&H80FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,2,40,40,220,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []

    if show_game_tag and game_name:
        events.append(
            f"Dialogue: 1,0:00:00.00,{_fmt_ass_time(game_tag_sec)},Tag,,0,0,0,,{game_name}"
        )

    if hook_text.strip():
        clean_hook = hook_text.strip().upper().replace("\n", " ")
        events.append(
            f"Dialogue: 3,0:00:00.00,{_fmt_ass_time(hook_dur)},Hook,,0,0,0,,{{\\fad(120,180)}}{clean_hook}"
        )

    if watermark:
        events.append(
            f"Dialogue: 1,0:00:00.00,0:05:00.00,Watermark,,0,0,0,,{watermark}"
        )

    # Group words into chunks of 3 inside Shorts safe area (center-ish, y=960)
    chunk_size = 3
    for i in range(0, len(captions), chunk_size):
        chunk = captions[i : i + chunk_size]
        if not chunk:
            continue
        for active_idx, active_item in enumerate(chunk):
            t_start = float(active_item["start"])
            t_end = float(active_item["end"])
            if active_idx + 1 < len(chunk):
                next_start = float(chunk[active_idx + 1]["start"])
                t_end = max(t_end, next_start)
            if t_end <= t_start:
                t_end = t_start + 0.15

            parts: list[str] = []
            for j, item in enumerate(chunk):
                txt = _censor_word(str(item["word"]).strip(), swear_filter)
                if j == active_idx:
                    parts.append(f"{{\\c{look['highlight_color']}}}{txt}{{\\c{look['primary_color']}}}")
                else:
                    parts.append(txt)
            line_text = f"{{\\pos({w // 2},{h // 2 + 20})}}" + " ".join(parts)
            events.append(
                f"Dialogue: 2,{_fmt_ass_time(t_start)},{_fmt_ass_time(t_end)},Default,,0,0,0,,{line_text}"
            )

    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def _get_video_dimensions(video_path: Path) -> tuple[int, int]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=s=x:p=0",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    w_s, h_s = out.split("x")
    return int(w_s), int(h_s)


def _pick_video_encoder() -> str:
    """Prefer NVIDIA NVENC on T4/RTX GPUs, fall back to libx264 on CPU."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["ffmpeg", "-encoders"], text=True, stderr=subprocess.DEVNULL
            )
            if "h264_nvenc" in out:
                return "h264_nvenc"
        except Exception:
            pass
    return "libx264"


def _compute_gameplay_crop(
    src_w: int, src_h: int, facecam_box: list[int]
) -> tuple[int, int, int, int]:
    """Compute a 1080x960-aspect (9:8) gameplay crop that never overlaps facecam_box."""
    target_ratio = 1080.0 / 960.0
    crop_h = src_h
    crop_w = min(src_w, int(round(crop_h * target_ratio)))

    fx, fy, fw, fh = facecam_box
    if fw <= 0 or fh <= 0:
        # Center crop when no facecam is defined
        return (src_w - crop_w) // 2, 0, crop_w, crop_h

    # Slide horizontal crop away from facecam center
    fc_center_x = fx + fw / 2.0
    if fc_center_x >= src_w / 2.0:
        # Facecam is on the right -> keep gameplay on the left
        gx = 0
        if gx + crop_w > fx and fx > 300:
            crop_w = max(320, fx)
            crop_h = min(src_h, int(round(crop_w / target_ratio)))
    else:
        # Facecam is on the left -> keep gameplay on the right
        gx = max(0, src_w - crop_w)
        if gx < fx + fw and (src_w - (fx + fw)) > 300:
            gx = fx + fw
            crop_w = src_w - gx
            crop_h = min(src_h, int(round(crop_w / target_ratio)))

    gy = (src_h - crop_h) // 2
    return int(gx), int(gy), int(crop_w), int(crop_h)


def render_short(
    raw_clip_path: Path,
    out_mp4_path: Path,
    captions: list[dict[str, Any]],
    cfg: dict[str, Any],
    look_key: str | None = None,
    layout: str | None = None,
    hook_text: str = "",
) -> Path:
    """Render a 1080x1920 30fps Short with selectable layout, captions, hook, and -14 LUFS."""
    render_cfg = cfg["render"]
    w = int(render_cfg["width"])
    h = int(render_cfg["height"])
    half_h = h // 2
    fps = int(render_cfg["fps"])
    lufs = int(render_cfg.get("loudness_lufs", -14))
    facecam_box = [int(v) for v in render_cfg.get("facecam_box", [0, 0, 0, 0])]
    layout_mode = layout or str(render_cfg.get("layout", "bottom"))

    if look_key is None:
        if render_cfg.get("random_look", True):
            look_key = random.choice(list(LOOK_PRESETS.keys()))
        else:
            look_key = render_cfg.get("selected_look", "neon_yellow")
    look = LOOK_PRESETS.get(look_key, LOOK_PRESETS["neon_yellow"])

    src_w, src_h = _get_video_dimensions(raw_clip_path)
    gx, gy, gw, gh = _compute_gameplay_crop(src_w, src_h, facecam_box)
    fx, fy, fw, fh = facecam_box
    has_facecam = fw > 0 and fh > 0 and layout_mode != "blur"

    with tempfile.TemporaryDirectory() as tmpdir:
        ass_path = Path(tmpdir) / "captions.ass"
        build_ass_subtitles(captions, look, cfg, ass_path, hook_text=hook_text)
        ass_escaped = str(ass_path).replace("\\", "/").replace(":", "\\:")

        if not has_facecam:
            filter_complex = (
                f"[0:v]split=2[bg][fg];"
                f"[bg]scale={w}:{h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{h},boxblur=25:5[blurred];"
                f"[fg]scale={w}:-2:force_original_aspect_ratio=decrease[game];"
                f"[blurred][game]overlay=(W-w)/2:(H-h)/2,ass='{ass_escaped}'[v]"
            )
        elif layout_mode == "stack":
            filter_complex = (
                f"[0:v]crop={fw}:{fh}:{fx}:{fy},"
                f"scale={w}:{half_h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{half_h}[top];"
                f"[0:v]crop={gw}:{gh}:{gx}:{gy},"
                f"scale={w}:{half_h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{half_h}[bot];"
                f"[top][bot]vstack=inputs=2,ass='{ass_escaped}'[v]"
            )
        elif layout_mode in ("pip_tl", "pip_tr", "pip_bl", "pip_br", "circle"):
            pip_w = 340
            pip_h = 340 if layout_mode == "circle" else 300
            px = w - pip_w - 36 if layout_mode in ("pip_tr", "pip_br") else 36
            py = h - pip_h - 220 if layout_mode in ("pip_bl", "pip_br") else 90
            circle_mask = (
                ",format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
                "a='if(lte(pow(X-W/2,2)+pow(Y-H/2,2),pow(min(W,H)/2,2)),255,0)'"
                if layout_mode == "circle"
                else ""
            )
            filter_complex = (
                f"[0:v]crop={gw}:{gh}:{gx}:{gy},"
                f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}[game];"
                f"[0:v]crop={fw}:{fh}:{fx}:{fy},"
                f"scale={pip_w}:{pip_h}:force_original_aspect_ratio=increase,"
                f"crop={pip_w}:{pip_h}{circle_mask}[cam];"
                f"[game][cam]overlay={px}:{py}:shortest=1,ass='{ass_escaped}'[v]"
            )
        else:  # "bottom" (default: gameplay top, facecam bottom)
            filter_complex = (
                f"[0:v]crop={gw}:{gh}:{gx}:{gy},"
                f"scale={w}:{half_h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{half_h}[top];"
                f"[0:v]crop={fw}:{fh}:{fx}:{fy},"
                f"scale={w}:{half_h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{half_h}[bot];"
                f"[top][bot]vstack=inputs=2,ass='{ass_escaped}'[v]"
            )

        encoder = _pick_video_encoder()
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_clip_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "0:a?",
            "-r",
            str(fps),
            "-c:v",
            encoder,
            "-preset",
            "fast",
            "-b:v",
            "6M",
            "-af",
            f"loudnorm=I={lufs}:TP=-1.5:LRA=11",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(out_mp4_path),
        ]
        logger.info("Rendering %s with %s (look=%s)...", out_mp4_path.name, encoder, look_key)
        subprocess.run(cmd, check=True)
    return out_mp4_path
