"""Main entry point for GTA 6 AI Clipper (CLI + Gradio Web GUI)."""

from __future__ import annotations

import argparse
import logging

from clipper.config import ensure_dirs, load_env
from clipper.doctor import run_doctor
from clipper.pipeline import run_pipeline
from clipper.ui import build_ui


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    load_env()
    ensure_dirs()

    parser = argparse.ArgumentParser(description="GTA 6 AI Clipper")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("doctor", help="Check Python, FFmpeg, GPU, Whisper, Gemini key, and disk")

    run_p = sub.add_parser("run", help="Run clipper headlessly on a video file or YouTube URL")
    run_p.add_argument("source", help="Path to recorded video or YouTube VOD URL")
    run_p.add_argument("--max-clips", type=int, default=10, help="Maximum clips to generate")

    ui_p = sub.add_parser("ui", help="Launch the Web GUI (default)")
    ui_p.add_argument("--share", action="store_true", help="Create public Gradio link (use on Kaggle)")
    ui_p.add_argument("--port", type=int, default=8770, help="Port for local web server")

    parser.add_argument("--share", action="store_true", help="Create public Gradio link (use on Kaggle)")
    parser.add_argument("--port", type=int, default=8770, help="Port for local web server")

    args = parser.parse_args()

    if args.command == "doctor":
        _, report = run_doctor()
        print(report)
    elif args.command == "run":
        run_pipeline(args.source, max_clips=args.max_clips, progress_cb=print)
    else:
        demo = build_ui()
        demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
