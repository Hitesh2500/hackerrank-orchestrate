"""Video segment analysis and timestamp formatting (issue #22).

``video_segment_metrics`` holds 594 rows for ~270 deliveries (2-4 consecutive windows each).
A row says: between ``segment_start_ms`` and ``segment_end_ms`` of the linked ORIGINAL video,
``playbacks_at_start`` viewers were watching at the start of the window, ``playbacks_at_end``
were still watching at its end and ``cta_clicks`` clicked the CTA inside it.  (The first window
of a delivery starts at 0 and its ``playbacks_at_start`` equals the delivery's ``video_starts``;
the windows of a delivery chain: window N's end playbacks == window N+1's start playbacks.)

Metrics (all deterministic, no model needed)
--------------------------------------------
``retention``        ``playbacks_at_end / playbacks_at_start`` (share of viewers that got through the window)
``cta_per_100``      ``100 * cta_clicks / playbacks_at_start``  (sample rationale: 29/549 -> "5.28 per 100",
                     7/980 -> "0.71"), rounded to 2 decimals for display

Cutoff and pooling
------------------
Only rows with ``reported_on <= as_of`` are visible.  Rows of different deliveries of the *same ad*
are pooled (counts summed) **only when the window bounds are identical** (``WindowStats.segment_ids``
/ ``delivery_ids`` list every contributing row); windows with different bounds are never merged,
so a pooled rate is always a rate over one well-defined slice of the video.

Strongest / weakest window
--------------------------
``strongest`` = highest ``cta_per_100`` (ties: higher click count, then earlier start); ``weakest``
= lowest (ties: later start).  Windows with fewer than ``MIN_PLAYBACKS`` viewers at the start are
ignored for the ranking (a handful of viewers makes a rate meaningless) unless nothing else is left.
``strongest_late`` is the best window that does not start at 0 -- the candidate to "move to the
opening" -- and ``opening`` is the window starting at 0.  Checked on the samples: case_34 selector
window 4-7.8 s 29/549 = 5.28 per 100 vs opening 7/980 = 0.71 (``video-segment_473`` vs
``video-segment_443``); case_01's best window is 3-4 s (36/690 = 5.22), cited as ``00:03–00:04``.

Timestamp formatting (verified on every timestamp in the sample output)
-----------------------------------------------------------------------
* ``MM:SS`` with zero-padded minutes and seconds: 3000 ms -> ``00:03``; 4000 -> ``00:04``.
* a single tenth is appended **only when it is non-zero**: 7800 ms -> ``00:07.8``; 4000 -> ``00:04``
  (never ``00:04.0``).  Milliseconds are rounded half-up to the nearest tenth first, so 7799 ->
  ``00:07.8`` and 10005 -> ``00:10`` (not ``00:10.0`` / ``00:10.005``).  A carry is possible:
  59 960 ms -> ``01:00``.
* window = ``start–end`` joined with an **en dash** (U+2013, no spaces): ``00:04–00:07.8``.
  The two ends are formatted independently.  Minutes keep counting past 59 (``61:05``).

Media metadata
--------------
:func:`media_info` reads cheap metadata from the files in ``dataset/media`` (28 ``.mp4``, 60
``.jpg``) without dependencies: file size, MP4 duration/dimensions from the ``moov`` boxes and
JPEG/PNG dimensions.  Frames are issue #4's job.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from campaign_agent.data import DataStore
from campaign_agent.data.models import Ad, Delivery, Request, VideoSegment

EN_DASH = "\u2013"
MIN_PLAYBACKS = 20  # ignore windows with fewer viewers than this when ranking (unless nothing else is left)


# --------------------------------------------------------------------------
# timestamp formatting
# --------------------------------------------------------------------------
def format_timestamp(ms: int | float) -> str:
    """``MM:SS`` or ``MM:SS.d`` (tenth shown only when non-zero; half-up rounding to a tenth)."""
    tenths_total = int((int(ms) + 50) // 100)  # half-up to 0.1 s, integer arithmetic
    seconds_total, tenth = divmod(tenths_total, 10)
    minutes, seconds = divmod(seconds_total, 60)
    base = f"{minutes:02d}:{seconds:02d}"
    return f"{base}.{tenth}" if tenth else base


def format_window(start_ms: int | float, end_ms: int | float) -> str:
    """``00:04–00:07.8`` -- two formatted bounds joined by an en dash."""
    return f"{format_timestamp(start_ms)}{EN_DASH}{format_timestamp(end_ms)}"


def format_seconds(ms: int | float) -> str:
    """Compact seconds for internal prose (``7.8``, ``3``) -- not the cited timestamp style."""
    return f"{ms / 1000:g}"


# --------------------------------------------------------------------------
# window statistics
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class WindowStats:
    """One window of one ad's video, pooled over deliveries with identical bounds."""

    ad_id: str
    start_ms: int
    end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None  # None when no contributing row reported a CTA count
    segment_ids: tuple[str, ...]
    delivery_ids: tuple[str, ...]

    @property
    def window(self) -> str:
        return format_window(self.start_ms, self.end_ms)

    @property
    def start_label(self) -> str:
        return format_timestamp(self.start_ms)

    @property
    def is_opening(self) -> bool:
        return self.start_ms == 0

    @property
    def retention(self) -> float | None:
        return None if self.playbacks_at_start <= 0 else self.playbacks_at_end / self.playbacks_at_start

    @property
    def retention_pct(self) -> float | None:
        r = self.retention
        return None if r is None else round(100 * r, 2)

    @property
    def cta_per_100(self) -> float | None:
        if self.cta_clicks is None or self.playbacks_at_start <= 0:
            return None
        return 100 * self.cta_clicks / self.playbacks_at_start

    @property
    def cta_per_100_rounded(self) -> float | None:
        v = self.cta_per_100
        return None if v is None else round(v, 2)

    @property
    def pooled(self) -> bool:
        return len(self.segment_ids) > 1

    def describe(self) -> str:
        """``29 CTA clicks from 549 playbacks at the start of 00:04–00:07.8 (5.28 per 100)``"""
        if self.cta_clicks is None:
            return f"{self.playbacks_at_start} playbacks at the start of {self.window} (no CTA count)"
        return (f"{self.cta_clicks} CTA clicks from {self.playbacks_at_start} playbacks at the start of "
                f"{self.window} ({self.cta_per_100:.2f} per 100)")

    def to_json(self) -> dict[str, Any]:
        return {
            "ad_id": self.ad_id, "start_ms": self.start_ms, "end_ms": self.end_ms, "window": self.window,
            "playbacks_at_start": self.playbacks_at_start, "playbacks_at_end": self.playbacks_at_end,
            "retention_pct": self.retention_pct, "cta_clicks": self.cta_clicks,
            "cta_per_100": self.cta_per_100_rounded, "segment_ids": list(self.segment_ids),
            "delivery_ids": list(self.delivery_ids),
        }


def _sum_cta(values: Iterable[int | None]) -> int | None:
    vals = [v for v in values if v is not None]
    return sum(vals) if vals else None


def pool_windows(ad_id: str, segments: Iterable[VideoSegment]) -> list[WindowStats]:
    """Pool rows with identical ``(start, end)`` bounds (rows of the same ad); ordered by start then end."""
    groups: dict[tuple[int, int], list[VideoSegment]] = {}
    for s in segments:
        groups.setdefault((s.segment_start_ms, s.segment_end_ms), []).append(s)
    out: list[WindowStats] = []
    for (start, end), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: (r.delivery_id, r.segment_report_id))
        out.append(WindowStats(
            ad_id, start, end,
            sum(r.playbacks_at_start for r in rows), sum(r.playbacks_at_end for r in rows),
            _sum_cta(r.cta_clicks for r in rows),
            tuple(r.segment_report_id for r in rows), tuple(dict.fromkeys(r.delivery_id for r in rows)),
        ))
    return out


def _rank_key(w: WindowStats) -> tuple[float, int, int]:
    return (w.cta_per_100 if w.cta_per_100 is not None else -1.0, w.cta_clicks or 0, -w.start_ms)


@dataclass(slots=True)
class AdVideoAnalysis:
    """All visible windows of one ad's video plus the standout windows."""

    ad_id: str
    windows: list[WindowStats]
    delivery_ids: tuple[str, ...]
    scope_ids: tuple[str, ...] = ()
    notes: list[str] = field(default_factory=list)

    # ---- selection --------------------------------------------------------------
    def _ranked(self) -> list[WindowStats]:
        big = [w for w in self.windows if w.playbacks_at_start >= MIN_PLAYBACKS and w.cta_per_100 is not None]
        return big or [w for w in self.windows if w.cta_per_100 is not None]

    @property
    def opening(self) -> WindowStats | None:
        return next((w for w in self.windows if w.is_opening), None)

    @property
    def strongest(self) -> WindowStats | None:
        r = self._ranked()
        return max(r, key=_rank_key) if r else None

    @property
    def weakest(self) -> WindowStats | None:
        r = self._ranked()
        return min(r, key=lambda w: (w.cta_per_100, -w.start_ms)) if r else None

    @property
    def strongest_late(self) -> WindowStats | None:
        late = [w for w in self._ranked() if not w.is_opening]
        return max(late, key=_rank_key) if late else None

    @property
    def biggest_drop(self) -> WindowStats | None:
        """Window with the lowest retention (where most viewers are lost)."""
        r = [w for w in self.windows if w.retention is not None and w.playbacks_at_start >= MIN_PLAYBACKS]
        return min(r, key=lambda w: (w.retention, w.start_ms)) if r else None

    def late_vs_opening_lift(self) -> float | None:
        """``strongest_late.cta_per_100 / opening.cta_per_100`` (None when undefined)."""
        late, op = self.strongest_late, self.opening
        if late is None or op is None or not op.cta_per_100:
            return None
        return late.cta_per_100 / op.cta_per_100

    def window_at(self, start_ms: int, end_ms: int) -> WindowStats | None:
        return next((w for w in self.windows if (w.start_ms, w.end_ms) == (start_ms, end_ms)), None)

    @property
    def source_ids(self) -> tuple[str, ...]:
        """Segment ids behind the opening and the standout windows (what an edit proposal cites)."""
        ids: list[str] = []
        for w in (self.strongest_late or self.strongest, self.opening):
            if w is not None:
                ids += list(w.segment_ids)
        return tuple(dict.fromkeys(ids))

    def to_json(self) -> dict[str, Any]:
        def j(w: WindowStats | None) -> dict[str, Any] | None:
            return None if w is None else w.to_json()
        return {
            "ad_id": self.ad_id, "delivery_ids": list(self.delivery_ids), "scope_ids": list(self.scope_ids),
            "windows": [w.to_json() for w in self.windows],
            "opening": j(self.opening), "strongest": j(self.strongest), "weakest": j(self.weakest),
            "strongest_late": j(self.strongest_late), "notes": list(self.notes),
        }


# --------------------------------------------------------------------------
# store-level helpers
# --------------------------------------------------------------------------
def visible_segments(store: DataStore, delivery_ids: Iterable[str], as_of: str) -> list[VideoSegment]:
    """Segment rows of ``delivery_ids`` reported on or before ``as_of``."""
    return [s for s in store.video_segments(list(delivery_ids)) if s.reported_on <= as_of]


def analyze_deliveries(store: DataStore, deliveries: Sequence[Delivery], as_of: str) -> list[AdVideoAnalysis]:
    """One analysis per ad over the given deliveries (rows visible at ``as_of``; identical windows pooled)."""
    by_ad: dict[str, list[Delivery]] = {}
    for d in deliveries:
        by_ad.setdefault(d.ad_id, []).append(d)
    out: list[AdVideoAnalysis] = []
    for ad_id, dels in by_ad.items():
        dmap = {d.delivery_id: d for d in dels}
        segs = visible_segments(store, dmap, as_of)
        if not segs:
            continue
        windows = pool_windows(ad_id, segs)
        used = tuple(dict.fromkeys(s.delivery_id for s in segs))
        notes: list[str] = []
        if len(used) > 1:
            shapes = {tuple(sorted((s.segment_start_ms, s.segment_end_ms) for s in segs if s.delivery_id == d))
                      for d in used}
            if len(shapes) > 1:
                notes.append("deliveries have different window bounds; only identical windows were pooled")
        out.append(AdVideoAnalysis(
            ad_id, windows, used, tuple(dict.fromkeys(dmap[d].scope_id for d in used)), notes,
        ))
    return out


def analyze_case_video(store: DataStore, request: Request, *, scope_ids: Iterable[str] | None = None
                       ) -> list[AdVideoAnalysis]:
    """Video analyses for the case's client deliveries (optionally restricted to ``scope_ids``)."""
    dels = [d for d in store.deliveries(request.case_id) if d.delivery_date <= request.as_of]
    if scope_ids is not None:
        keep = set(scope_ids)
        dels = [d for d in dels if d.scope_id in keep]
    return analyze_deliveries(store, dels, request.as_of)


def analysis_for_ad(analyses: Iterable[AdVideoAnalysis], ad_id: str) -> AdVideoAnalysis | None:
    return next((a for a in analyses if a.ad_id == ad_id), None)


# --------------------------------------------------------------------------
# media metadata (no dependencies)
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MediaInfo:
    ad_id: str
    path: str  # dataset-relative
    exists: bool
    kind: str  # video | image | other | none
    extension: str
    size_bytes: int | None = None
    duration_ms: int | None = None
    width: int | None = None
    height: int | None = None

    @property
    def duration_label(self) -> str | None:
        return None if self.duration_ms is None else format_timestamp(self.duration_ms)

    def to_json(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__slots__}


def _mp4_boxes(buf: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size, typ = struct.unpack_from(">I4s", buf, pos)
        header = 8
        if size == 1:
            if pos + 16 > end:
                return
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        yield typ, pos + header, pos + size
        pos += size


def _mp4_metadata(path: Path) -> tuple[int | None, int | None, int | None]:
    """``(duration_ms, width, height)`` from ``moov`` (None where absent).  Reads only the box tree."""
    data = path.read_bytes()
    dur = w = h = None
    for typ, s, e in _mp4_boxes(data, 0, len(data)):
        if typ != b"moov":
            continue
        for t2, s2, e2 in _mp4_boxes(data, s, e):
            if t2 == b"mvhd":
                ver = data[s2]
                if ver == 1:
                    ts, du = struct.unpack_from(">IQ", data, s2 + 20)
                else:
                    ts, du = struct.unpack_from(">II", data, s2 + 12)
                if ts:
                    dur = round(1000 * du / ts)
            elif t2 == b"trak" and w is None:
                for t3, s3, e3 in _mp4_boxes(data, s2, e2):
                    if t3 == b"tkhd":
                        ww, hh = struct.unpack_from(">II", data, e3 - 8)
                        if ww and hh:  # audio tracks have 0x0
                            w, h = ww >> 16, hh >> 16
    return dur, w, h


def _image_size(path: Path) -> tuple[int | None, int | None]:
    data = path.read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return struct.unpack_from(">II", data, 16)
    if data[:2] == b"\xff\xd8":
        pos = 2
        while pos + 9 < len(data):
            if data[pos] != 0xFF:
                pos += 1
                continue
            marker = data[pos + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                pos += 2
                continue
            (length,) = struct.unpack_from(">H", data, pos + 2)
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack_from(">HH", data, pos + 5)
                return w, h
            pos += 2 + length
    return None, None


def media_info(store: DataStore, ad: Ad) -> MediaInfo:
    """Cheap file metadata for an ad's creative (never raises on unreadable / missing files)."""
    p = store.media_path(ad)
    ext = Path(ad.media_path).suffix.lower().lstrip(".") if ad.media_path else ""
    if p is None or not ad.media_path:
        return MediaInfo(ad.ad_id, ad.media_path or "", False, "none", ext)
    kind = "video" if ext in {"mp4", "mov", "m4v"} else "image" if ext in {"jpg", "jpeg", "png", "gif", "webp"} else "other"
    if not p.is_file():
        return MediaInfo(ad.ad_id, ad.media_path, False, kind, ext)
    size = p.stat().st_size
    dur = w = h = None
    try:
        if kind == "video":
            dur, w, h = _mp4_metadata(p)
        elif kind == "image":
            w, h = _image_size(p)
    except (OSError, struct.error, IndexError):  # corrupt file: keep what we have
        pass
    return MediaInfo(ad.ad_id, ad.media_path, True, kind, ext, size, dur, w, h)
