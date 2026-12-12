"""Deterministic creative-recommendation candidates."""

import csv
import json

import pytest

from campaign_agent.data import DataStore, load_requests
from campaign_agent.engine.creative import creative_candidates, creative_candidates_detailed, make_creative_fn
from campaign_agent.paths import DATASET_DIR
from campaign_agent.pipeline import PipelineHooks, build_plan

SAMPLE_WITH_RECS = {"case_01", "case_30", "case_32", "case_33", "case_34", "case_636", "case_637"}


@pytest.fixture(scope="module")
def store():
    with DataStore() as s:
        yield s


@pytest.fixture(scope="module")
def results(store):
    hooks = PipelineHooks(creative_fn=make_creative_fn(store))
    reqs = load_requests(DATASET_DIR / "sample_marketing_requests.csv")
    return {r.case_id: build_plan(store, r, hooks, strict=True) for r in reqs}


@pytest.fixture(scope="module")
def expected():
    with open(DATASET_DIR / "sample_output.csv", newline="", encoding="utf-8") as f:
        return {r["case_id"]: json.loads(r["creative_recommendations_json"]) for r in csv.DictReader(f)}


def test_emission_matches_the_37_samples_exactly(results, expected):
    emitted = {c for c, res in results.items() if res.row.creative_recommendations}
    assert emitted == SAMPLE_WITH_RECS == {c for c, e in expected.items() if e}


def test_ad_and_reference_match_samples(results, expected):
    for cid in ("case_01", "case_34", "case_32", "case_33", "case_636", "case_637"):
        got, want = results[cid].row.creative_recommendations[0], expected[cid][0]
        assert got["ad_variant_id"] == want["ad_variant_id"], cid
    for cid in ("case_01", "case_34", "case_636", "case_637"):
        assert results[cid].row.creative_recommendations[0]["reference"] == expected[cid][0]["reference"], cid
        assert results[cid].row.creative_recommendations[0].get("source_id") == expected[cid][0].get("source_id"), cid
    assert results["case_636"].row.creative_recommendations[0]["element"] == "second sentence of the copy"
    assert results["case_33"].row.creative_recommendations[0]["element"] == "delivery copy"


def test_video_recommendation_cites_window_and_rates(results):
    rec = results["case_34"].row.creative_recommendations[0]
    assert rec["reference"] == "00:04\u201300:07.8" and rec["source_id"] == "video-segment_473"
    assert "29 CTA clicks from 549 playbacks" in rec["reason"] and "5.28 per 100" in rec["reason"]
    assert "0.71 per 100" in rec["reason"]
    assert results["case_01"].row.creative_recommendations[0]["reference"] == "00:03\u201300:04"


def test_output_shape_and_citations(results):
    allowed = {"ad_variant_id", "element", "proposed_change", "reference", "reason", "source_id"}
    for res in results.values():
        for rec in res.row.creative_recommendations:
            assert set(rec) <= allowed and "source_ids" not in rec  # internal key stripped by the pipeline
            assert rec["element"] and rec["proposed_change"]
        cited = {r["source_id"] for r in res.row.evidence_refs}
        for rec in res.row.creative_recommendations:
            if rec.get("source_id"):
                assert rec["source_id"] in cited
        assert res.ref_problems == []  # strict build_plan also enforces this


def test_peer_idea_is_cited_and_flagged(results):
    res = results["case_33"]
    rec = res.row.creative_recommendations[0]
    assert rec["source_id"] == "ad_91" and "Free Delivery" in rec["reference"]
    assert "not a fair benchmark" in rec["reason"] and "delivery_736" in rec["reason"]
    assert {"ad_91", "delivery_736"} <= res.evidence.peer_ids


def test_copy_edit_quotes_the_existing_line_and_borrows_a_sibling_line(results):
    rec = results["case_636"].row.creative_recommendations[0]
    assert rec["reference"] == "Run the assigned steps and check the result in your practice organization."
    assert "ad_187" in rec["proposed_change"] and "Verify the assigned workflow result" in rec["proposed_change"]
    assert results["case_30"].row.creative_recommendations[0]["element"] == "primary copy"


def test_make_creative_fn_signature_and_direct_call(store, results):
    fn = make_creative_fn(store)
    res = results["case_34"]
    assert fn(res) == creative_candidates(store, res.request, res.constraints, res.plan, res.pairs, res.proposed,
                                          res.comparisons)
    assert fn(results["case_02"]) == []
    # without an explicit proposal list the candidates ask the test designer themselves
    direct = creative_candidates(store, res.request, res.constraints, res.plan, res.pairs)
    assert direct[0]["source_id"] == "video-segment_473" and "source_ids" in direct[0]


def test_detailed_candidates_expose_structure_for_an_llm(store, results):
    res = results["case_34"]
    (cand,) = creative_candidates_detailed(store, res.request, res.constraints, res.plan, res.pairs, res.proposed)
    assert cand.kind == "video_window" and cand.needs_visual
    assert cand.evidence["window"]["cta_per_100"] == 5.28 and cand.evidence["opening"]["cta_per_100"] == 0.71


def test_new_creative_brief_has_null_ad_id_and_scene_copy_cta(store):
    from campaign_agent.data import load_all_requests
    reqs = load_all_requests()
    r = reqs["case_275"]  # "a brief for one new still-image ad" (Renault, borrows from Ford Pro UK)
    hooks = PipelineHooks(creative_fn=make_creative_fn(store))
    recs = build_plan(store, r, hooks, strict=True).row.creative_recommendations
    assert [x["ad_variant_id"] for x in recs] == [None, None, None]
    assert [x["element"] for x in recs] == ["image scene", "headline and copy", "call to action"]
