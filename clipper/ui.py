"""Gradio Web GUI for Facecam selection, Cloud/Local clipping, and Review/Export."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np

from clipper.config import CLIPS_DIR, LOOK_PRESETS, load_config, save_config
from clipper.doctor import run_doctor
from clipper.facecam import auto_detect_facecam
from clipper.pipeline import download_vod_if_url, process_single_moment, run_pipeline
from clipper.renderer import render_short
from clipper.uploader import finish_auth_with_code, get_auth_url, upload_short_private
from clipper.watcher import Moment

_CLICK_STATE: dict[str, Any] = {"pt1": None, "frame": None}


def _draw_facecam_box(frame_rgb: np.ndarray, box: list[int]) -> np.ndarray:
    img = frame_rgb.copy()
    x, y, w, h = [int(v) for v in box]
    if w > 0 and h > 0:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 100), 4)
        cv2.putText(
            img,
            f"FACECAM ({x},{y},{w}x{h})",
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 100),
            2,
        )
    return img


def grab_preview_frame(source: str, at_seconds: float):
    video_path, _ = download_vod_if_url(source)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(at_seconds)) * 1000.0)
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok or frame_bgr is None:
        raise RuntimeError("Could not read frame from video.")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    _CLICK_STATE["frame"] = frame_rgb
    _CLICK_STATE["pt1"] = None
    cfg = load_config()
    box = cfg["render"].get("facecam_box", [0, 0, 0, 0])
    return _draw_facecam_box(frame_rgb, box), f"Loaded frame ({frame_rgb.shape[1]}x{frame_rgb.shape[0]}). Click top-left then bottom-right of your facecam."


def on_image_click(evt: gr.SelectData, fx: int, fy: int, fw: int, fh: int):
    frame = _CLICK_STATE.get("frame")
    if frame is None:
        return None, fx, fy, fw, fh, "Grab a frame first."
    cx, cy = int(evt.index[0]), int(evt.index[1])
    if _CLICK_STATE["pt1"] is None:
        _CLICK_STATE["pt1"] = (cx, cy)
        return _draw_facecam_box(frame, [fx, fy, fw, fh]), fx, fy, fw, fh, f"Corner 1 set at ({cx}, {cy}). Now click the opposite corner of your facecam."
    x1, y1 = _CLICK_STATE["pt1"]
    _CLICK_STATE["pt1"] = None
    nx, ny = min(x1, cx), min(y1, cy)
    nw, nh = abs(cx - x1), abs(cy - y1)
    box = [nx, ny, nw, nh]
    return _draw_facecam_box(frame, box), nx, ny, nw, nh, f"Facecam box selected: x={nx}, y={ny}, w={nw}, h={nh}. Click 'Save Settings' below."


def update_box_preview(fx: int, fy: int, fw: int, fh: int):
    frame = _CLICK_STATE.get("frame")
    if frame is None:
        return None
    return _draw_facecam_box(frame, [fx, fy, fw, fh])


LAYOUT_CHOICES = [
    ("Gameplay Top + Face Bottom", "bottom"),
    ("Face Top + Gameplay Bottom", "stack"),
    ("Floating Face (Bottom-Right)", "pip_br"),
    ("Floating Face (Bottom-Left)", "pip_bl"),
    ("Floating Face (Top-Right)", "pip_tr"),
    ("Floating Face (Top-Left)", "pip_tl"),
    ("Circle Facecam", "circle"),
    ("Blurred Full Frame (No Facecam)", "blur"),
]


def auto_detect_and_preview(source: str, at_seconds: float):
    video_path, _ = download_vod_if_url(source)
    box = auto_detect_facecam(video_path)
    img, _ = grab_preview_frame(source, at_seconds)
    frame = _CLICK_STATE.get("frame")
    if frame is not None and box[2] > 0:
        img = _draw_facecam_box(frame, box)
        msg = f"Auto-detected facecam: x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]}. Click 'Save Settings' or click image to adjust."
    else:
        msg = "No persistent corner facecam detected automatically. Click top-left then bottom-right on the image to set manually."
    return img, box[0], box[1], box[2], box[3], msg


def save_setup_settings(
    game: str,
    language: str,
    watermark: str,
    layout: str,
    fx: int,
    fy: int,
    fw: int,
    fh: int,
    channel_url: str,
) -> str:
    cfg = load_config()
    cfg["project"]["game"] = game.strip() or "GTA 6"
    cfg["project"]["language"] = language.strip() or "Hinglish"
    cfg["project"]["watermark"] = watermark.strip()
    cfg["render"]["layout"] = layout
    cfg["render"]["facecam_box"] = [int(fx), int(fy), int(fw), int(fh)]
    cfg["gemini"]["channel_url"] = channel_url.strip()
    save_config(cfg)
    return "Settings saved to config.toml!"


def list_generated_clips() -> list[tuple[str, str]]:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, str]] = []
    for meta_file in sorted(CLIPS_DIR.glob("*.json"), reverse=True):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        label = f"[{meta['score']}/10] {meta['title']} ({meta['clip_id']})"
        items.append((label, meta["clip_id"]))
    return items


def load_clip_details(clip_id: str):
    if not clip_id:
        return None, "", "", "", "", "", "neon_yellow", "bottom"
    meta = json.loads((CLIPS_DIR / f"{clip_id}.json").read_text(encoding="utf-8"))
    captions_text = json.dumps(meta.get("captions", []), indent=2, ensure_ascii=False)
    cfg = load_config()
    return (
        meta["video_path"],
        meta["title"],
        meta.get("hook", ""),
        " ".join(meta.get("hashtags", [])),
        f"Score: {meta['score']}/10 | Mood: {meta['mood']} | Excite: {meta.get('excite_score', 0)} | {meta.get('reason', '')}",
        captions_text,
        "neon_yellow",
        cfg["render"].get("layout", "bottom"),
    )


def rerender_clip(
    clip_id: str,
    title: str,
    hook_text: str,
    hashtags_str: str,
    captions_json: str,
    look_key: str,
    layout_key: str,
):
    if not clip_id:
        return None, "Select a clip first."
    meta_path = CLIPS_DIR / f"{clip_id}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    captions = json.loads(captions_json)
    cfg = load_config()
    out_mp4 = Path(meta["video_path"])
    render_short(
        Path(meta["raw_path"]),
        out_mp4,
        captions,
        cfg,
        look_key=look_key,
        layout=layout_key,
        hook_text=hook_text,
    )

    meta["title"] = title
    meta["hook"] = hook_text
    meta["hashtags"] = hashtags_str.split()
    meta["captions"] = captions
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(out_mp4), f"Re-rendered {clip_id} (look={look_key}, layout={layout_key})!"


def export_all_clips_zip() -> str:
    zip_path = CLIPS_DIR / "all_shorts_export.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for mp4 in CLIPS_DIR.glob("*.mp4"):
            zf.write(mp4, arcname=mp4.name)
    return str(zip_path)


def upload_selected_clip(clip_id: str) -> str:
    if not clip_id:
        return "Select a clip first."
    meta = json.loads((CLIPS_DIR / f"{clip_id}.json").read_text(encoding="utf-8"))
    vid = upload_short_private(
        Path(meta["video_path"]),
        meta["title"],
        meta.get("hashtags", []),
        meta.get("full_stream_url", ""),
    )
    return f"Uploaded as PRIVATE to YouTube! Video ID: {vid}"


def build_ui() -> gr.Blocks:
    cfg = load_config()
    fx, fy, fw, fh = cfg["render"].get("facecam_box", [0, 0, 0, 0])

    with gr.Blocks(title="GTA 6 AI Clipper") as demo:
        gr.Markdown("# GTA 6 AI Clipper (Cloud Kaggle T4 / Local)")

        with gr.Tab("1. Setup & Facecam GUI"):
            with gr.Row():
                src_input = gr.Textbox(
                    label="Recorded Video Path or YouTube VOD URL",
                    placeholder="/kaggle/input/.../stream.mp4 or https://youtube.com/watch?v=...",
                )
                frame_time = gr.Number(label="Preview at (seconds)", value=60)
                grab_btn = gr.Button("Grab Frame", variant="primary")
                auto_fc_btn = gr.Button("Auto-Detect Facecam")

            preview_img = gr.Image(
                label="Click Top-Left then Bottom-Right of your Facecam",
                interactive=True,
            )
            click_status = gr.Textbox(label="Facecam Selector Status", interactive=False)

            with gr.Row():
                fx_in = gr.Number(label="Facecam X", value=fx, precision=0)
                fy_in = gr.Number(label="Facecam Y", value=fy, precision=0)
                fw_in = gr.Number(label="Facecam Width (0 = no facecam)", value=fw, precision=0)
                fh_in = gr.Number(label="Facecam Height", value=fh, precision=0)

            with gr.Row():
                game_in = gr.Textbox(label="Game Name", value=cfg["project"]["game"])
                lang_in = gr.Textbox(label="Spoken Language", value=cfg["project"]["language"])
                layout_in = gr.Dropdown(
                    label="Short Layout",
                    choices=LAYOUT_CHOICES,
                    value=cfg["render"].get("layout", "bottom"),
                )
                watermark_in = gr.Textbox(
                    label="Custom Watermark (optional, leave blank for none)",
                    value=cfg["project"].get("watermark", ""),
                    placeholder="@yourhandle",
                )
                channel_in = gr.Textbox(
                    label="YouTube Channel URL (optional)",
                    value=cfg["gemini"].get("channel_url", ""),
                )

            with gr.Row():
                save_btn = gr.Button("Save Settings", variant="primary")
                doc_btn = gr.Button("Run Doctor Check")
            setup_out = gr.Textbox(label="Status / Doctor Output", lines=6, interactive=False)

            grab_btn.click(
                grab_preview_frame, [src_input, frame_time], [preview_img, click_status]
            )
            auto_fc_btn.click(
                auto_detect_and_preview,
                [src_input, frame_time],
                [preview_img, fx_in, fy_in, fw_in, fh_in, click_status],
            )
            preview_img.select(
                on_image_click,
                [fx_in, fy_in, fw_in, fh_in],
                [preview_img, fx_in, fy_in, fw_in, fh_in, click_status],
            )
            for comp in (fx_in, fy_in, fw_in, fh_in):
                comp.change(update_box_preview, [fx_in, fy_in, fw_in, fh_in], [preview_img])

            save_btn.click(
                save_setup_settings,
                [game_in, lang_in, watermark_in, layout_in, fx_in, fy_in, fw_in, fh_in, channel_in],
                [setup_out],
            )
            doc_btn.click(lambda: run_doctor()[1], outputs=[setup_out])

        with gr.Tab("2. Auto-Clip & Manual Timestamp"):
            clip_src = gr.Textbox(
                label="Video Path or YouTube URL",
                placeholder="Same as Setup tab or paste path/URL",
            )
            with gr.Row():
                max_clips_in = gr.Slider(1, 30, value=5, step=1, label="Max Auto Clips")
                run_btn = gr.Button("Run AI Clipper", variant="primary")

            gr.Markdown("### Or Clip a Specific Timestamp Manually")
            with gr.Row():
                manual_ts = gr.Number(label="Moment Timestamp (seconds)", value=120)
                manual_btn = gr.Button("Clip This Moment")

            run_log = gr.Textbox(label="Progress Log", lines=10, interactive=False)

            def _run_auto(source: str, max_c: int):
                logs: list[str] = []
                run_pipeline(source, max_clips=int(max_c), progress_cb=logs.append)
                return "\n".join(logs)

            def _run_manual(source: str, ts: float):
                vpath, yt = download_vod_if_url(source)
                m = Moment(timestamp=float(ts), score_boost=1.0, reasons=["manual"])
                meta = process_single_moment(
                    vpath, m, load_config(), f"manual_{int(ts)}", full_stream_url=yt or ""
                )
                return f"Done: {meta['title']} (Score {meta['score']}/10) -> {meta['video_path']}"

            run_btn.click(_run_auto, [clip_src, max_clips_in], [run_log])
            manual_btn.click(_run_manual, [clip_src, manual_ts], [run_log])

        with gr.Tab("3. Review, Edit & Export"):
            with gr.Row():
                clip_dropdown = gr.Dropdown(label="Select Clip", choices=list_generated_clips())
                refresh_btn = gr.Button("Refresh Clips")
                zip_btn = gr.Button("Download All (ZIP)")

            zip_file = gr.File(label="Exported ZIP")
            with gr.Row():
                clip_video = gr.Video(label="Rendered Short Preview")
                with gr.Column():
                    score_info = gr.Textbox(label="AI Score & Mood", interactive=False)
                    title_edit = gr.Textbox(label="Title")
                    hook_edit = gr.Textbox(label="Opening Hook Banner (top, first 4.5s)")
                    hash_edit = gr.Textbox(label="Hashtags")
                    with gr.Row():
                        look_dd = gr.Dropdown(
                            label="Visual Look",
                            choices=list(LOOK_PRESETS.keys()),
                            value="neon_yellow",
                        )
                        layout_dd = gr.Dropdown(
                            label="Layout",
                            choices=LAYOUT_CHOICES,
                            value=cfg["render"].get("layout", "bottom"),
                        )
                    captions_edit = gr.Textbox(label="Captions JSON (editable)", lines=9)
                    with gr.Row():
                        rerender_btn = gr.Button("Re-Render Clip", variant="primary")
                        yt_btn = gr.Button("Upload to YouTube (Private)")
                    review_status = gr.Textbox(label="Action Status", interactive=False)

            refresh_btn.click(
                lambda: gr.Dropdown(choices=list_generated_clips()), outputs=[clip_dropdown]
            )
            clip_dropdown.change(
                load_clip_details,
                [clip_dropdown],
                [clip_video, title_edit, hook_edit, hash_edit, score_info, captions_edit, look_dd, layout_dd],
            )
            rerender_btn.click(
                rerender_clip,
                [clip_dropdown, title_edit, hook_edit, hash_edit, captions_edit, look_dd, layout_dd],
                [clip_video, review_status],
            )
            zip_btn.click(export_all_clips_zip, outputs=[zip_file])
            yt_btn.click(upload_selected_clip, [clip_dropdown], [review_status])

            with gr.Accordion("YouTube Login Setup (for Kaggle / First-Time Auth)", open=False):
                gr.Markdown(
                    "1. Put `youtube_client.json` in the project folder.\n"
                    "2. Click **Get Login Link**, open it, allow access, and paste the code below."
                )
                with gr.Row():
                    auth_url_btn = gr.Button("Get Login Link")
                    auth_url_box = gr.Textbox(label="Google Login URL", interactive=False)
                with gr.Row():
                    auth_code_in = gr.Textbox(label="Paste Authorization Code")
                    auth_save_btn = gr.Button("Save YouTube Login")
                auth_status = gr.Textbox(label="YouTube Auth Status", interactive=False)
                auth_url_btn.click(get_auth_url, outputs=[auth_url_box])
                auth_save_btn.click(finish_auth_with_code, [auth_code_in], [auth_status])

    return demo
