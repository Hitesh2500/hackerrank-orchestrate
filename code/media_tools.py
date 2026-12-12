"""Content-addressed visual retrieval for local stills, galleries and served video windows."""

from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path


_USAGE = Counter()


def media_usage():
    return dict(_USAGE)


def count_ocr_call():
    _USAGE["fresh_ocr_calls"] += 1


def cached_ocr(sha, time_ms):
    record = catalogue().get("frame_ocr", {}).get(sha, {}).get(str(time_ms))
    if record:
        _USAGE["frame_ocr_cache_hits"] += 1
    return record


@lru_cache(maxsize=1)
def catalogue():
    p = Path(__file__).with_name("media_observations.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


@lru_cache(maxsize=512)
def _digest(path, size, modified):
    _USAGE["asset_file_reads"] += 1
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _item(ad, scope, delivery, rel, dataset, segments):
    path = (Path(dataset) / rel).resolve()
    if not path.is_relative_to(Path(dataset).resolve()) or not path.is_file():
        return None
    stat = path.stat()
    sha = _digest(path, stat.st_size, stat.st_mtime_ns)
    item = {"ad_id": ad["ad_id"], "scope_id": scope, "media_path": rel, "sha256": sha}
    if delivery:
        item["delivery_id"] = delivery
    lookup = catalogue()
    if path.suffix.lower() == ".mp4":
        spans = lookup.get("videos", {}).get(sha, [])
        start = min((s["segment_start_ms"] for s in segments), default=0)
        end = max((s["segment_end_ms"] for s in segments), default=None)
        exact = next((v for v in spans if v["start_ms"] == start and v["end_ms"] == end), None)
        if end is None:
            exact = max(spans, default=None, key=lambda v: v["end_ms"]-v["start_ms"])
        if exact:
            item.update(description=exact["description"], segment_start_ms=exact["start_ms"],
                        segment_end_ms=exact["end_ms"], sampled_times_ms=exact["sampled_times_ms"])
        else:
            item.update(segment_start_ms=start, segment_end_ms=end)
        item["range_type"] = "served playback" if segments else "catalogue asset"
        item["segment_report_ids"] = [s["segment_report_id"] for s in segments]
    else:
        item["description"] = lookup.get("images", {}).get(sha)
        item["range_type"] = "image"
    if item.get("description"):
        _USAGE["visual_description_cache_hits"] += 1
        item["method"] = "visual observation cache verified against local SHA-256"
        return item
    from creative import _inspect_frame
    import subprocess
    t = ((item.get("segment_start_ms") or 0) + (item.get("segment_end_ms") or 0)) // 2
    try:
        observed = _inspect_frame(path, t, sha)
    except (OSError, RuntimeError, subprocess.SubprocessError):
        observed = ""
    item.update(method="local English OCR", description=observed, sampled_times_ms=[t])
    return item


def inspect_ad(evidence, ad, scope_id, dataset, delivery_id=None):
    deliveries = evidence["deliveries"] + evidence.get("peer_deliveries", [])
    segments = evidence["video_segment_metrics"] + evidence.get("peer_video_segment_metrics", [])
    matched = [d["delivery_id"] for d in deliveries if d["ad_id"] == ad["ad_id"]
               and (scope_id is None or d["scope_id"] == scope_id)]
    by_delivery = {d: [s for s in segments if s["delivery_id"] == d
                        and s["reported_on"] <= evidence["request"]["as_of"]] for d in matched}
    if delivery_id is None and matched:
        delivery_id = max(matched, key=lambda d: len(by_delivery[d]))
    records = by_delivery.get(delivery_id, [])
    return [item for rel in (ad["media_path"] or "").splitlines() if rel
            for item in [_item(ad, scope_id, delivery_id, rel, dataset, records)] if item]
