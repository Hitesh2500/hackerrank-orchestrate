"""Creative inspection: images, video frames at timestamps, duration and loudness."""
from __future__ import annotations

import base64
import io
import json
import re
import subprocess
from pathlib import Path

from PIL import Image

from . import data

MAX_SIDE = 768


def resolve(path: str) -> Path:
    """Map an ads.media_path to a file inside dataset/; refuse anything outside it."""
    p = (data.MEDIA_ROOT / path.strip()).resolve()
    root = data.MEDIA_ROOT.resolve()
    if root not in p.parents or not p.is_file():
        raise FileNotFoundError(f"media not found in dataset: {path}")
    return p


def _jpeg_b64(img: Image.Image) -> str:
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def image_b64(path: str) -> tuple[dict, str]:
    p = resolve(path)
    with Image.open(p) as im:
        info = {"path": path, "kind": "image", "width": im.width, "height": im.height}
        return info, _jpeg_b64(im)


def video_info(path: str) -> dict:
    p = resolve(path)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
         "-of", "json", str(p)], capture_output=True, text=True, check=True).stdout)
    streams = probe.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    info = {"path": path, "kind": "video", "duration_ms": int(float(probe["format"]["duration"]) * 1000),
            "width": v.get("width"), "height": v.get("height"),
            "has_audio_stream": any(s.get("codec_type") == "audio" for s in streams)}
    if info["has_audio_stream"]:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(p), "-vn", "-af", "volumedetect",
                            "-f", "null", "-"], capture_output=True, text=True)
        m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", r.stderr)
        x = re.search(r"max_volume:\s*(-?[\d.]+) dB", r.stderr)
        if m:
            info["mean_volume_db"] = float(m.group(1))
            info["max_volume_db"] = float(x.group(1)) if x else None
            info["audibly_silent"] = info["max_volume_db"] is not None and info["max_volume_db"] <= -60
    return info


def video_frame_b64(path: str, at_ms: int) -> str:
    p = resolve(path)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{at_ms / 1000:.3f}", "-i", str(p),
                        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                       capture_output=True, check=True)
    if not r.stdout:
        raise ValueError(f"no frame at {at_ms} ms")
    with Image.open(io.BytesIO(r.stdout)) as im:
        return _jpeg_b64(im)


def default_times(duration_ms: int, n: int = 6) -> list[int]:
    if duration_ms <= 0:
        return [0]
    step = duration_ms / n
    return [int(step * i + step / 2) for i in range(n)]


def fmt_ts(ms: int) -> str:
    """00:04 for whole seconds, 00:07.8 otherwise (the sample's style)."""
    minutes, rest = divmod(int(round(ms / 100)) * 100, 60000)
    sec = rest / 1000
    if rest % 1000 == 0:
        return f"{minutes:02d}:{int(sec):02d}"
    return f"{minutes:02d}:{sec:04.1f}"
