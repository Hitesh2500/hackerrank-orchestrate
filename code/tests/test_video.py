"""Video segment analysis and timestamp formatting (issue #22)."""

import pytest

from campaign_agent.data import DataStore, load_all_requests
from campaign_agent.engine import video as V


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def reqs():
    return load_all_requests()


# ---- formatting -------------------------------------------------------------------------------
@pytest.mark.parametrize("ms,expected", [
    (0, "00:00"), (3000, "00:03"), (4000, "00:04"), (7800, "00:07.8"), (7799, "00:07.8"),
    (10005, "00:10"), (1168, "00:01.2"), (2033, "00:02"), (59960, "01:00"), (61000, "01:01"), (3661000, "61:01"),
])
def test_format_timestamp(ms, expected):
    assert V.format_timestamp(ms) == expected


def test_format_window_matches_every_sample_reference():
    assert V.format_window(3000, 4000) == "00:03\u201300:04"  # case_01 / output_json.md
    assert V.format_window(4000, 7800) == "00:04\u201300:07.8"  # case_34
    assert "-" not in V.format_window(0, 1000) and "\u2013" in V.format_window(0, 1000)


# ---- case_34 / case_01 -----------------------------------------------------------------------
def test_case_34_selector_vs_opening(store, reqs):
    (an,) = V.analyze_case_video(store, reqs["case_34"])
    assert an.ad_id == "ad_13"
    sel, opening = an.strongest, an.opening
    assert (sel.window, sel.cta_clicks, sel.playbacks_at_start) == ("00:04\u201300:07.8", 29, 549)
    assert sel.cta_per_100_rounded == 5.28 and sel.segment_ids == ("video-segment_473",)
    assert (opening.window, opening.cta_clicks, opening.playbacks_at_start) == ("00:00\u201300:03", 7, 980)
    assert opening.cta_per_100_rounded == 0.71 and opening.segment_ids == ("video-segment_443",)
    assert an.strongest_late is sel and an.weakest is opening
    assert 7 < an.late_vs_opening_lift() < 8
    assert round(opening.retention_pct, 1) == 61.0  # 598 / 980


def test_case_01_strongest_window_is_00_03_to_00_04(store, reqs):
    an = V.analysis_for_ad(V.analyze_case_video(store, reqs["case_01"]), "ad_13")
    assert an.strongest.window == "00:03\u201300:04"
    assert an.strongest.segment_ids == ("video-segment_02",)  # the sample cites video-segment_02
    assert (an.strongest.cta_clicks, an.strongest.playbacks_at_start) == (36, 690)


# ---- cutoff and pooling -----------------------------------------------------------------------
def test_segments_after_as_of_are_dropped(store, reqs):
    dels = [d for d in store.deliveries("case_01") if d.delivery_id == "delivery_03"]
    assert V.analyze_deliveries(store, dels, "2026-05-28")  # reported_on == as_of is visible
    assert V.analyze_deliveries(store, dels, "2026-05-27") == []  # reported the next day


def test_identical_windows_are_pooled_across_deliveries(store, reqs):
    an = V.analysis_for_ad(V.analyze_case_video(store, reqs["case_04"]), "ad_14")
    w = an.windows[0]
    assert w.pooled and len(w.segment_ids) == 4 and len(w.delivery_ids) == 4
    rows = [r for r in store.video_segments(w.delivery_ids) if (r.segment_start_ms, r.segment_end_ms) == (w.start_ms, w.end_ms)]
    assert w.playbacks_at_start == sum(r.playbacks_at_start for r in rows) == 3016
    assert w.cta_clicks == sum(r.cta_clicks for r in rows) == 55


def test_different_windows_are_never_merged(store):
    base = store.video_segments(["delivery_520"])
    a = V.pool_windows("ad_x", base)
    other = [type(base[0])("video-segment_x", "delivery_zz", 0, 3500, 100, 50, 1, "2026-01-01")]
    pooled = V.pool_windows("ad_x", [*base, *other])
    assert len(pooled) == len(a) + 1  # 0-3500 stays its own window next to 0-3000
    assert next(w for w in pooled if w.end_ms == 3000).playbacks_at_start == 980


def test_small_windows_do_not_win_the_ranking():
    mk = lambda s, e, p, c: V.WindowStats("ad_x", s, e, p, p // 2, c, (f"video-segment_{s}",), ("delivery_1",))
    an = V.AdVideoAnalysis("ad_x", [mk(0, 1000, 500, 5), mk(1000, 2000, 3, 2)], ("delivery_1",))
    assert an.strongest.start_ms == 0  # 2/3 viewers would be 66 per 100 but is below MIN_PLAYBACKS


# ---- media metadata -----------------------------------------------------------------------------
def test_media_info_video_and_image(store):
    vid = V.media_info(store, store.ad("ad_13"))
    assert vid.kind == "video" and vid.exists and vid.extension == "mp4" and vid.size_bytes > 10_000
    assert vid.duration_ms and vid.duration_ms >= 10005  # segments are measured from the start of this video
    assert vid.width and vid.height
    img = V.media_info(store, store.ad("ad_102"))
    assert img.kind == "image" and img.width and img.height and img.duration_ms is None
    assert V.media_info(store, store.ad("ad_12")).kind == "none"  # ad_12 has no media_path


def test_all_segment_windows_fit_inside_the_video(store, reqs):
    for cid in ("case_01", "case_34", "case_04"):
        for an in V.analyze_case_video(store, reqs[cid]):
            info = V.media_info(store, store.ad(an.ad_id))
            assert info.duration_ms and max(w.end_ms for w in an.windows) <= info.duration_ms
