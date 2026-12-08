"""Optional YouTube Data API v3 uploader (always PRIVATE first)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from clipper.config import ROOT_DIR

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
CLIENT_SECRET_PATH = ROOT_DIR / "youtube_client.json"
TOKEN_PATH = ROOT_DIR / "youtube_token.json"


def get_auth_url() -> str:
    """Generate a Google OAuth URL for manual/Kaggle login."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not CLIENT_SECRET_PATH.exists():
        raise FileNotFoundError(
            "youtube_client.json not found. Download OAuth Desktop credentials from Google Cloud Console."
        )
    flow = InstalledAppFlow.from_client_secrets_file(
        str(CLIENT_SECRET_PATH), SCOPES, redirect_uri="urn:ietf:wg:oauth:2.0:oob"
    )
    auth_url, _ = flow.authorization_url(prompt="consent", access_type="offline")
    return auth_url


def finish_auth_with_code(code: str) -> str:
    """Exchange pasted authorization code for youtube_token.json (works on Kaggle)."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_secrets_file(
        str(CLIENT_SECRET_PATH), SCOPES, redirect_uri="urn:ietf:wg:oauth:2.0:oob"
    )
    flow.fetch_token(code=code.strip())
    TOKEN_PATH.write_text(flow.credentials.to_json(), encoding="utf-8")
    return "YouTube login saved to youtube_token.json!"


def upload_short_private(
    video_path: Path,
    title: str,
    hashtags: list[str],
    full_stream_url: str = "",
) -> str:
    """Upload a Short to YouTube as PRIVATE. Returns the uploaded video ID."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    if not CLIENT_SECRET_PATH.exists():
        raise FileNotFoundError(
            "youtube_client.json not found. Download OAuth Desktop credentials from Google Cloud Console."
        )

    creds: Credentials | None = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as exc:
                raise RuntimeError(
                    "YouTube login expired (invalid_grant). Delete youtube_token.json and log in again."
                ) from exc
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET_PATH), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")

    youtube = build("youtube", "v3", credentials=creds)
    desc_lines = [" ".join(hashtags)]
    if full_stream_url:
        desc_lines.append(f"Full stream: {full_stream_url}")

    body: dict[str, Any] = {
        "snippet": {
            "title": title[:100],
            "description": "\n\n".join(desc_lines),
            "categoryId": "20",  # Gaming
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), chunksize=1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    return str(response["id"])
