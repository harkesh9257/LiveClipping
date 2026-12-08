"""System health check ('doctor') command reporting in plain words."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass

from clipper.config import DATA_DIR, get_gemini_api_key


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def check_python() -> CheckResult:
    ver = sys.version_info
    ok = ver >= (3, 10)
    detail = f"Python {ver.major}.{ver.minor}.{ver.micro}" + (
        " (OK)" if ok else " (Need Python 3.10+)"
    )
    return CheckResult("Python", ok, detail)


def check_ffmpeg() -> CheckResult:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return CheckResult(
            "FFmpeg",
            False,
            "ffmpeg not found on PATH. Install ffmpeg (with libass) first.",
        )
    try:
        out = subprocess.check_output(
            [ffmpeg_path, "-filters"], text=True, stderr=subprocess.STDOUT, timeout=10
        )
        has_ass = "ass" in out or "subtitles" in out
        detail = f"Found at {ffmpeg_path}" + (
            " (libass subtitles OK)" if has_ass else " (WARNING: libass filter missing)"
        )
        return CheckResult("FFmpeg", has_ass, detail)
    except Exception as exc:
        return CheckResult("FFmpeg", False, f"FFmpeg check failed: {exc}")


def check_gpu() -> CheckResult:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5,
        ).strip()
        if out:
            gpus = [line.strip() for line in out.splitlines() if line.strip()]
            return CheckResult(
                "NVIDIA GPU",
                True,
                f"Detected {len(gpus)} GPU(s): {', '.join(gpus)} -> will use Whisper large-v3",
            )
    except Exception:
        pass
    return CheckResult(
        "NVIDIA GPU",
        True,
        "No local NVIDIA GPU detected -> will use CPU mode (large-v3-turbo). On Kaggle T4 x2, GPU will be auto-detected.",
    )


def check_packages() -> CheckResult:
    required = [
        ("faster_whisper", "faster-whisper"),
        ("google.genai", "google-genai"),
        ("cv2", "opencv-python-headless"),
        ("yt_dlp", "yt-dlp"),
        ("gradio", "gradio"),
    ]
    missing = []
    for mod, pkg in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        return CheckResult(
            "Python Packages",
            False,
            f"Missing: {', '.join(missing)}. Run: pip install -r requirements.txt",
        )
    return CheckResult("Python Packages", True, "All core packages installed.")


def check_gemini_key() -> CheckResult:
    key = get_gemini_api_key()
    if not key:
        return CheckResult(
            "Gemini API Key",
            False,
            "GEMINI_API_KEY is empty. Get one at https://aistudio.google.com/apikey and add it to .env or Kaggle Secrets.",
        )
    return CheckResult("Gemini API Key", True, "GEMINI_API_KEY is set (hidden for safety).")


def check_disk() -> CheckResult:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(DATA_DIR)
    free_gb = usage.free / (1024**3)
    ok = free_gb >= 5.0
    detail = f"{free_gb:.1f} GB free" + (
        " (OK)" if ok else " (Low disk space! Keep at least 5 GB free for raw clips)"
    )
    return CheckResult("Disk Space", ok, detail)


def run_doctor() -> tuple[bool, str]:
    """Run all checks and return (all_critical_ok, formatted_report)."""
    checks = [
        check_python(),
        check_ffmpeg(),
        check_gpu(),
        check_packages(),
        check_gemini_key(),
        check_disk(),
    ]
    lines = ["=== GTA 6 AI Clipper Doctor ==="]
    all_ok = True
    for c in checks:
        icon = "[OK]" if c.ok else "[FIX]"
        if not c.ok:
            all_ok = False
        lines.append(f"{icon} {c.name}: {c.detail}")
    return all_ok, "\n".join(lines)
