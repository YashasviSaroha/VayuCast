"""Download NASA FIRMS fire files and keep the raw CSVs unchanged."""

from __future__ import annotations

from pathlib import Path

import time

import requests

USER_AGENT = "VayuCast/0.1 (Delhi PM2.5 research)"


def download_file(url: str, destination: Path) -> Path:
    """Download one FIRMS CSV if it is not already stored."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    last_error = None
    for attempt in range(5):
        try:
            with requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=180, stream=True) as response:
                response.raise_for_status()
                temporary = destination.with_suffix(destination.suffix + ".part")
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            handle.write(chunk)
                temporary.replace(destination)
            return destination
        except requests.RequestException as error:
            last_error = error
            time.sleep(2 ** attempt)
    raise RuntimeError(f"FIRMS download failed for {url}: {last_error}")
