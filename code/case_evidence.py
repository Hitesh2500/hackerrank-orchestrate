"""Retrieve the evidence visible for a client case. Uses only the Python standard library."""

import argparse
import csv
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path


DATASET = Path(__file__).resolve().parents[1] / "dataset"
TABLES = (
    "case_scopes", "delivery_report", "ads", "outcome_reports",
    "secondary_reports", "ad_limits", "ab_tests", "video_segment_metrics",
)


def get_request(dataset, case_id, sample):
    name = "sample_marketing_requests.csv" if sample else "marketing_requests.csv"
    with (dataset / name).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["case_id"] == case_id:
                return row
    raise ValueError(f"{case_id} does not appear in {name}")


def get_brief(dataset, campaign_id):
    for path in sorted((dataset / "campaign_briefs").glob("*.md")):
        content = path.read_text(encoding="utf-8")
        if any("**Campaign ID**" in line and f"`{campaign_id}`" in line
               for line in content.splitlines()):
            return {"path": str(path.relative_to(dataset)), "text": content}
    raise ValueError(f"No brief found for {campaign_id}")


def get_case_evidence(case_id, sample=False, dataset=DATASET):
    """Get client deliveries, their visible report histories, and current case scopes.

    Preserve IDs, reporting dates and missing values. Named external reference
    deliveries and their records have separate peer_* lists. A reference may
    be a past client flight or a competitor ad and is never a rollout candidate.
    """
    request = get_request(dataset, case_id, sample)
    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for table in TABLES:
            uri = (dataset / (table + ".sqlite")).resolve().as_uri() + "?mode=ro"
            db.execute(f"ATTACH DATABASE ? AS {table}", (uri,))

        parameters = dict(request)

        def rows(sql):
            return [dict(row) for row in db.execute(sql, parameters)]

        scopes = "SELECT * FROM case_scopes WHERE case_id = :case_id"
        deliveries = f"""
            SELECT d.* FROM delivery_report AS d JOIN ({scopes}) AS s USING (scope_id)
            WHERE d.delivery_date <= :as_of
        """
        def related_reports(selection):
            return {
                table: rows(f"""
                    SELECT r.* FROM {table} AS r JOIN ({selection}) AS d USING (delivery_id)
                    WHERE r.reported_on <= :as_of ORDER BY r.delivery_id, r.reported_on, r.rowid
                """)
                for table in ("outcome_reports", "secondary_reports", "ab_tests", "video_segment_metrics")
            }

        evidence = {
            "request": request,
            "brief": get_brief(dataset, request["campaign_id"]),
            "scopes": rows(scopes + " ORDER BY scope_id"),
            "deliveries": rows(deliveries + " ORDER BY delivery_id"),
            "ads": rows(f"""
                SELECT a.* FROM ads AS a
                WHERE a.ad_id IN (SELECT ad_id FROM ({deliveries})) ORDER BY a.ad_id
            """),
            "ad_limits": rows(f"""
                SELECT l.* FROM ad_limits AS l JOIN ({scopes}) AS s USING (scope_id)
                WHERE l.reported_on <= :as_of AND l.effective_on <= :as_of
                ORDER BY l.scope_id, l.ad_id, l.effective_on, l.reported_on
            """),
            **related_reports(deliveries),
        }
        question = request["question"].casefold()
        named = sorted(set(re.findall(r"\bdelivery_[a-z0-9]+\b", question)))
        external = []
        if named:
            for index, identifier in enumerate(named):
                parameters[f"ref{index}"] = identifier
            placeholders = ",".join(f":ref{i}" for i in range(len(named)))
            external = rows(f"""
                SELECT d.* FROM delivery_report AS d WHERE d.delivery_id IN ({placeholders})
                AND d.delivery_date <= :as_of ORDER BY d.delivery_id
            """)
        # A competitor's artwork can be needed even when the named delivery is
        # a client reference flight. Link the catalogue to actual peer records.
        peer_catalog = rows("""
            SELECT DISTINCT brand FROM ads WHERE campaign_id = :campaign_id AND ad_source = 'peer'
        """)
        mentioned = [a["brand"].casefold() for a in peer_catalog if a["brand"].casefold() in question]
        if mentioned or (not named and re.search(r"\b(peer|competitor|benchmark)\b", question)):
            archive = rows("""
                SELECT d.*, a.brand FROM delivery_report AS d JOIN ads AS a USING (ad_id)
                JOIN case_scopes AS s USING (scope_id)
                WHERE a.campaign_id = :campaign_id AND a.ad_source = 'peer'
                AND s.case_id IS NULL AND d.delivery_date <= :as_of ORDER BY d.delivery_id
            """)
            external.extend(d for d in archive if not mentioned or d["brand"].casefold() in mentioned)
        local_ids = {d["delivery_id"] for d in evidence["deliveries"]}
        external = list({d["delivery_id"]: d for d in external if d["delivery_id"] not in local_ids}.values())
        evidence["peer_deliveries"] = external
        for key in ("ads", "scopes", "outcome_reports", "secondary_reports", "ab_tests", "video_segment_metrics"):
            evidence["peer_" + key] = []
        if external:
            for i, record in enumerate(external):
                parameters[f"external{i}"] = record["delivery_id"]
            placeholders = ",".join(f":external{i}" for i in range(len(external)))
            selection = f"SELECT * FROM delivery_report WHERE delivery_id IN ({placeholders})"
            evidence["peer_ads"] = rows(f"SELECT * FROM ads WHERE ad_id IN (SELECT ad_id FROM ({selection})) ORDER BY ad_id")
            evidence["peer_scopes"] = rows(f"SELECT * FROM case_scopes WHERE scope_id IN (SELECT scope_id FROM ({selection})) ORDER BY scope_id")
            evidence.update({"peer_" + key: value for key, value in related_reports(selection).items()})
        return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id")
    parser.add_argument("--sample", action="store_true", help="Use the worked-example request set")
    args = parser.parse_args()
    print(json.dumps(get_case_evidence(args.case_id, args.sample), indent=2, ensure_ascii=False))
