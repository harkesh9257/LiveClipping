"""Configuration and environment helpers for GTA 6 AI Clipper."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib  # type: ignore

import tomli_w

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.toml"
ENV_PATH = ROOT_DIR / ".env"
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLIPS_DIR = DATA_DIR / "clips"
LOGS_DIR = DATA_DIR / "logs"

LOOK_PRESETS: dict[str, dict[str, Any]] = {
    "neon_yellow": {
        "name": "Neon Yellow",
        "primary_color": "&H00FFFFFF",
        "highlight_color": "&H0000FFFF",  # ASS BGR: Yellow
        "outline_color": "&H00000000",
        "font_name": "Arial Black",
        "font_size": 74,
        "zoom": 1.0,
    },
    "cyber_pink": {
        "name": "Cyber Pink",
        "primary_color": "&H00FFFFFF",
        "highlight_color": "&H009314FF",  # ASS BGR: Deep Pink
        "outline_color": "&H00101010",
        "font_name": "Impact",
        "font_size": 78,
        "zoom": 1.04,
    },
    "mint_green": {
        "name": "Mint Green",
        "primary_color": "&H00FFFFFF",
        "highlight_color": "&H0080FF00",  # ASS BGR: Bright Mint
        "outline_color": "&H00000000",
        "font_name": "Arial Black",
        "font_size": 72,
        "zoom": 1.02,
    },
    "fire_orange": {
        "name": "Fire Orange",
        "primary_color": "&H00FFFFFF",
        "highlight_color": "&H00008CFF",  # ASS BGR: Orange
        "outline_color": "&H00000000",
        "font_name": "Arial Black",
        "font_size": 76,
        "zoom": 1.03,
    },
}


def ensure_dirs() -> None:
    """Create required data directories if they do not exist."""
    for directory in (DATA_DIR, RAW_DIR, CLIPS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_env() -> None:
    """Load secrets from .env without overriding existing environment variables."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from environment or .env."""
    load_env()
    return os.environ.get("GEMINI_API_KEY", "").strip()


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load config.toml as a nested dictionary."""
    ensure_dirs()
    with open(path, "rb") as f:
        return tomllib.load(f)


def save_config(cfg: dict[str, Any], path: Path = CONFIG_PATH) -> None:
    """Persist configuration dictionary back to config.toml."""
    with open(path, "wb") as f:
        tomli_w.dump(cfg, f)
