from __future__ import annotations

from datetime import date
from typing import Any, Iterable

from .models import CaseEvidence, Dataset, MarketingRequest


def _date_is_on_or_before(value: Any, cutoff: date, *, field: str) -> bool:
    if not isinstance(value, str):
        raise ValueError(f"Expected ISO date in {field}, got {value!r}")
    try:
        record_date = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date in {field}: {value!r}") from exc
    return record_date <= cutoff


def _with_status(row: dict[str, Any], *, table: str) -> dict[str, Any]:
    result = dict(row)
    if table == "outcome_reports":
        result["status"] = "pending" if row["count"] is None else "confirmed"
    elif table == "secondary_reports":
        if row["numerator"] is None:
            result["status"] = "pending"
        elif row["denominator"] in (None, 0):
            result["status"] = "unavailable"
        else:
            result["status"] = "confirmed"
    return result


class EvidenceRetriever:
    """Retrieves all linked evidence visible at a request's as_of cutoff."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        self._scopes = dataset.table("case_scopes")
        self._ads = dataset.table("ads")
        self._deliveries = dataset.table("delivery_report")
        self._outcomes = dataset.table("outcome_reports")
        self._secondary = dataset.table("secondary_reports")
        self._limits = dataset.table("ad_limits")
        self._ab_tests = dataset.table("ab_tests")
        self._video_segments = dataset.table("video_segment_metrics")

        self._scopes_by_id = {row["scope_id"]: row for row in self._scopes}
        self._ads_by_id = {row["ad_id"]: row for row in self._ads}
        self._deliveries_by_id = {
            row["delivery_id"]: row for row in self._deliveries
        }
        self._ads_by_campaign: dict[str, list[dict[str, Any]]] = {}
        for row in self._ads:
            self._ads_by_campaign.setdefault(row["campaign_id"], []).append(row)

    def retrieve(self, case_id: str) -> CaseEvidence:
        try:
            request = self.dataset.requests_by_case[case_id]
        except KeyError as exc:
            raise KeyError(f"Unknown scored case_id: {case_id}") from exc
        return self.retrieve_request(request)

    def retrieve_request(self, request: MarketingRequest) -> CaseEvidence:
        cutoff = request.as_of
        case_scopes = [
            row for row in self._scopes if row["case_id"] == request.case_id
        ]
        if not case_scopes:
            raise ValueError(f"No scopes found for case_id {request.case_id}")
        case_scope_ids = {row["scope_id"] for row in case_scopes}
        campaign_ads = self._ads_by_campaign.get(request.campaign_id, [])
        campaign_ad_ids = {row["ad_id"] for row in campaign_ads}
        peer_ad_ids = {
            row["ad_id"] for row in campaign_ads if row["ad_source"] == "peer"
        }
        client_ad_ids = campaign_ad_ids - peer_ad_ids

        included_deliveries: dict[str, tuple[dict[str, Any], set[str]]] = {}

        def include_delivery(row: dict[str, Any], role: str) -> None:
            delivery_id = row["delivery_id"]
            if delivery_id not in included_deliveries:
                included_deliveries[delivery_id] = (row, set())
            included_deliveries[delivery_id][1].add(role)

        campaign_delivery_ids: set[str] = set()
        for row in self._deliveries:
            if not _date_is_on_or_before(
                row["delivery_date"], cutoff, field="delivery_date"
            ):
                continue
            if row["scope_id"] in case_scope_ids:
                include_delivery(row, "case_scope")
            if row["ad_id"] in peer_ad_ids:
                scope = self._scopes_by_id.get(row["scope_id"])
                if scope is None:
                    raise ValueError(
                        f"Delivery {row['delivery_id']} references unknown scope "
                        f"{row['scope_id']}"
                    )
                if scope["case_id"] is None:
                    include_delivery(row, "peer")
            if row["ad_id"] in client_ad_ids:
                campaign_delivery_ids.add(row["delivery_id"])

        comparison_ids = {
            row["comparison_id"]
            for row in self._ab_tests
            if row["delivery_id"] in campaign_delivery_ids
            and _date_is_on_or_before(
                row["reported_on"], cutoff, field="ab_tests.reported_on"
            )
        }

        comparison_rows: list[dict[str, Any]] = []
        for row in self._ab_tests:
            if row["comparison_id"] not in comparison_ids:
                continue
            if not _date_is_on_or_before(
                row["reported_on"], cutoff, field="ab_tests.reported_on"
            ):
                continue
            delivery = self._deliveries_by_id.get(row["delivery_id"])
            if delivery is None:
                raise ValueError(
                    f"A/B record references unknown delivery {row['delivery_id']}"
                )
            if not _date_is_on_or_before(
                delivery["delivery_date"], cutoff, field="delivery_date"
            ):
                continue
            comparison_rows.append(dict(row))
            include_delivery(delivery, "comparison")

        delivery_rows = [
            {
                **row,
                "evidence_roles": sorted(roles),
            }
            for _, (row, roles) in sorted(included_deliveries.items())
        ]
        delivery_ids = set(included_deliveries)
        scope_ids = {row["scope_id"] for row in delivery_rows}
        related_scopes = [
            self._scopes_by_id[scope_id]
            for scope_id in sorted(scope_ids - case_scope_ids)
            if scope_id in self._scopes_by_id
        ]
        if len(related_scopes) != len(scope_ids - case_scope_ids):
            missing = sorted(
                scope_ids - case_scope_ids - {row["scope_id"] for row in related_scopes}
            )
            raise ValueError(f"Deliveries reference unknown scopes: {', '.join(missing)}")

        related_ad_ids = {row["ad_id"] for row in delivery_rows}
        ad_ids = campaign_ad_ids | related_ad_ids
        ads = [self._ads_by_id[ad_id] for ad_id in sorted(ad_ids) if ad_id in self._ads_by_id]
        if len(ads) != len(ad_ids):
            missing = sorted(ad_ids - {row["ad_id"] for row in ads})
            raise ValueError(f"Deliveries reference unknown ads: {', '.join(missing)}")

        outcome_reports = [
            _with_status(row, table="outcome_reports")
            for row in self._outcomes
            if row["delivery_id"] in delivery_ids
            and _date_is_on_or_before(
                row["reported_on"], cutoff, field="outcome_reports.reported_on"
            )
        ]
        secondary_reports = [
            _with_status(row, table="secondary_reports")
            for row in self._secondary
            if row["delivery_id"] in delivery_ids
            and _date_is_on_or_before(
                row["reported_on"], cutoff, field="secondary_reports.reported_on"
            )
        ]

        relevant_limit_rows = [
            row
            for row in self._limits
            if row["scope_id"] in case_scope_ids
            and row["ad_id"] in campaign_ad_ids
            and _date_is_on_or_before(
                row["reported_on"], cutoff, field="ad_limits.reported_on"
            )
            and _date_is_on_or_before(
                row["effective_on"], cutoff, field="ad_limits.effective_on"
            )
        ]
        latest_limit_key: dict[tuple[str, str], tuple[date, date]] = {}
        for row in relevant_limit_rows:
            key = (row["scope_id"], row["ad_id"])
            dates = (
                date.fromisoformat(row["effective_on"]),
                date.fromisoformat(row["reported_on"]),
            )
            if key not in latest_limit_key or dates > latest_limit_key[key]:
                latest_limit_key[key] = dates
        ad_limits = []
        for row in sorted(
            relevant_limit_rows,
            key=lambda item: (
                item["scope_id"],
                item["ad_id"],
                item["effective_on"],
                item["reported_on"],
                item["limit_id"],
            ),
        ):
            key = (row["scope_id"], row["ad_id"])
            dates = (
                date.fromisoformat(row["effective_on"]),
                date.fromisoformat(row["reported_on"]),
            )
            ad_limits.append(
                {**row, "is_current": dates == latest_limit_key[key]}
            )

        video_segments = [
            dict(row)
            for row in self._video_segments
            if row["delivery_id"] in delivery_ids
            and _date_is_on_or_before(
                row["reported_on"], cutoff, field="video_segment_metrics.reported_on"
            )
        ]

        return CaseEvidence(
            request=request,
            brief=self.dataset.briefs[request.campaign_id],
            case_scopes=tuple(case_scopes),
            related_scopes=tuple(related_scopes),
            ads=tuple(ads),
            deliveries=tuple(delivery_rows),
            outcome_reports=tuple(outcome_reports),
            secondary_reports=tuple(secondary_reports),
            ad_limits=tuple(ad_limits),
            ab_tests=tuple(comparison_rows),
            video_segments=tuple(video_segments),
        )

    def retrieve_all(self) -> Iterable[CaseEvidence]:
        for request in self.dataset.requests:
            yield self.retrieve_request(request)
