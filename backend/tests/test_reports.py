from datetime import datetime

import pytest

from app.schemas.report import TrafficSummary
from app.services import report_service


class SummaryCursor:
    def __init__(self):
        self.queries = []
        self.fetchall_results = iter([
            [{"hour": 8, "two_w": 1, "four_w": 2, "other": 0}],
            [{"hour": 8, "average_seconds": 12.5, "vehicles": 3}],
        ])

    def execute(self, query, parameters):
        self.queries.append((query, parameters))

    def fetchall(self):
        return next(self.fetchall_results)

    def fetchone(self):
        return {"count": 0}


def test_to_utc_converts_pht_to_utc():
    assert report_service.to_utc(datetime(2026, 12, 2, 8, 0)) == datetime(2026, 12, 2, 0, 0)


def test_today_range_uses_the_pht_day():
    # 17:00 UTC on 1 Dec is already 01:00 PHT on 2 Dec.
    start, end = report_service.today_range_pht(datetime(2026, 12, 1, 17, 0))
    assert start == datetime(2026, 12, 2, 0, 0)
    assert end == datetime(2026, 12, 3, 0, 0)


def test_csv_has_header_and_rows():
    body = report_service.to_csv(["Hour", "Total"], [["08:00", 3]]).decode("utf-8-sig")
    assert body.splitlines() == ["Hour,Total", "08:00,3"]


def test_pdf_is_a_pdf_even_without_rows():
    assert report_service.to_pdf("Traffic volume", "sub", ["Hour"], []).startswith(b"%PDF")


def test_unknown_report_type_is_rejected():
    with pytest.raises(ValueError):
        report_service.build_table("Nope", None, datetime.now(), datetime.now(), None)


def test_traffic_summary_includes_filtered_hourly_wait_averages():
    cursor = SummaryCursor()

    summary = report_service.traffic_summary(
        cursor,
        datetime(2026, 12, 2, 8),
        datetime(2026, 12, 2, 17),
        "north",
    )

    assert summary["hourly_wait"] == [
        {"hour": "08:00", "average_seconds": 12.5, "vehicles": 3}
    ]
    response = TrafficSummary.model_validate(summary)
    assert response.hourly_wait[0].average_seconds == 12.5
    wait_query, parameters = cursor.queries[-1]
    assert "FROM vehicle_waits" in wait_query
    assert "arrived_at >= %(start)s AND arrived_at < %(end)s" in wait_query
    assert "road_end = %(road_end)s" in wait_query
    assert parameters["road_end"] == "north"
