"""HTML route for the reporting interface.

Serves the reports page, the traffic summary used by the dashboard and the
reports page, and the CSV/PDF export (administrators only).

Example:
    GET /reports
    GET /api/v1/reports/summary?from=2026-12-02T08:00&to=2026-12-02T17:00&end=both
    GET /api/v1/reports/export?format=csv&type=Traffic%20volume
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response

from ..schemas.report import TrafficSummary
from ..services import report_service
from .auth import get_admin_user, get_current_user


router = APIRouter()
FRONTEND_PUBLIC_DIR = Path(__file__).resolve().parents[3] / "frontend" / "public"


@router.get("/reports", include_in_schema=False)
async def reports_page() -> FileResponse:
    """Serve the reports frontend.

    Example:
        GET /reports -> 200 text/html (reports.html)
    """
    return FileResponse(FRONTEND_PUBLIC_DIR / "reports.html")


def _range_and_end(
    from_: datetime | None,
    to: datetime | None,
    end: str,
) -> tuple[datetime, datetime, str | None]:
    """Default to today (PHT); inputs are naive PHT datetimes."""
    if (from_ is None) != (to is None):
        raise HTTPException(400, "Provide both 'from' and 'to', or neither.")
    if from_ is None:
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        from_, to = report_service.today_range_pht(now_utc)
    if to <= from_:
        raise HTTPException(400, "'to' must be after 'from'.")
    return from_, to, report_service.END_FILTERS[end]


def _query(callback):
    from .. import main as backend_main

    if not backend_main.connection or not backend_main.cursor:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    with backend_main.database_lock:
        try:
            result = callback(backend_main.cursor)
            backend_main.connection.commit()
            return result
        except Exception:
            backend_main.connection.rollback()
            raise


@router.get(
    "/api/v1/reports/summary",
    response_model=TrafficSummary,
    tags=["Reports"],
    summary="Traffic statistics for a PHT date range (default: today)",
)
async def traffic_summary(
    _: Annotated[dict[str, Any], Depends(get_current_user)],
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: datetime | None = None,
    end: Literal["both", "north", "south"] = "both",
) -> dict[str, Any]:
    start, stop, road_end = _range_and_end(from_, to, end)
    return _query(
        lambda cursor: report_service.traffic_summary(cursor, start, stop, road_end)
    )


@router.get(
    "/api/v1/reports/export",
    tags=["Reports"],
    summary="Export a report as CSV or PDF (administrators only)",
)
async def export_report(
    _: Annotated[dict[str, Any], Depends(get_admin_user)],
    type: Literal[
        "Traffic volume", "Average wait", "Event history", "Emergency activations"
    ],
    format: Literal["csv", "pdf"],
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: datetime | None = None,
    end: Literal["both", "north", "south"] = "both",
) -> Response:
    if type == "Average wait":
        raise HTTPException(400, "Wait time data is not available yet.")
    start, stop, road_end = _range_and_end(from_, to, end)
    title, header, rows = _query(
        lambda cursor: report_service.build_table(type, cursor, start, stop, road_end)
    )
    stamp = f"{start:%Y%m%d-%H%M}_{stop:%Y%m%d-%H%M}"
    filename = f"smartlane-{title.lower().replace(' ', '-')}-{stamp}.{format}"
    if format == "csv":
        body, media_type = report_service.to_csv(header, rows), "text/csv"
    else:
        subtitle = f"{start:%d %b %Y %H:%M} to {stop:%d %b %Y %H:%M} PHT · End: {end}"
        body = report_service.to_pdf(title, subtitle, header, rows)
        media_type = "application/pdf"
    return Response(
        content=body,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
