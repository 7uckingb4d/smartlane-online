"""HTML route for the system-settings interface.

Serves the settings page and the JSON routes that read and save signal timing
(``system_settings``) and pairing rules (``pairing_rules``).  Saving also
refreshes the in-memory ``DecisionModule`` so changes apply without a restart.

Example:
    GET /settings
    GET /api/v1/settings
    PUT /api/v1/settings   (administrator only)
"""

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from ..schemas.auth import MessageResponse
from ..schemas.setting import SettingsResponse, SettingsUpdate
from .auth import get_admin_user, get_current_user


router = APIRouter()
FRONTEND_PUBLIC_DIR = Path(__file__).resolve().parents[3] / "frontend" / "public"


@router.get("/settings", include_in_schema=False)
async def settings_page() -> FileResponse:
    """Serve the settings frontend.

    Example:
        GET /settings -> 200 text/html (settings.html)
    """
    return FileResponse(FRONTEND_PUBLIC_DIR / "settings.html")


TIMING_KEYS = ("red_clearance_s", "min_green_s", "max_green_s", "emergency_hold_s")


def _read_settings(cursor: Any) -> dict[str, Any]:
    cursor.execute(
        "SELECT setting_key, setting_value FROM system_settings "
        "WHERE setting_key = ANY(%s)",
        (list(TIMING_KEYS),),
    )
    timing = {row["setting_key"]: int(row["setting_value"]) for row in cursor.fetchall()}
    cursor.execute(
        "SELECT pairing_rules.rule_id, pairing_rules.class_a_id, "
        "pairing_rules.class_b_id, pairing_rules.allowed, "
        "a.class_code AS code_a, b.class_code AS code_b "
        "FROM pairing_rules "
        "JOIN vehicle_classes a ON a.class_id = pairing_rules.class_a_id "
        "JOIN vehicle_classes b ON b.class_id = pairing_rules.class_b_id "
        "ORDER BY pairing_rules.rule_id"
    )
    rules = cursor.fetchall()
    return {
        **timing,
        "pairing": [
            {
                "rule_id": row["rule_id"],
                "pair": f"{row['code_a']} + {row['code_b']}",
                "allowed": row["allowed"],
            }
            for row in rules
        ],
        "_rules": rules,
    }


@router.get(
    "/api/v1/settings",
    response_model=SettingsResponse,
    tags=["Settings"],
    summary="Get signal timing and pairing rules",
)
async def get_settings(
    _: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    from .. import main as backend_main

    if not backend_main.connection or not backend_main.cursor:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    with backend_main.database_lock:
        try:
            result = _read_settings(backend_main.cursor)
            backend_main.connection.commit()
        except Exception:
            backend_main.connection.rollback()
            raise
    return result


@router.put(
    "/api/v1/settings",
    response_model=MessageResponse,
    tags=["Settings"],
    summary="Save signal timing and pairing rules",
)
async def save_settings(
    changes: SettingsUpdate,
    request: Request,
    admin: Annotated[dict[str, Any], Depends(get_admin_user)],
) -> dict[str, str]:
    from .. import main as backend_main

    if changes.min_green_s > changes.max_green_s:
        raise HTTPException(400, "Minimum green cannot exceed maximum green.")
    if not backend_main.connection or not backend_main.cursor:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    connection, cursor = backend_main.connection, backend_main.cursor
    with backend_main.database_lock:
        try:
            for key in TIMING_KEYS:
                cursor.execute(
                    "UPDATE system_settings SET setting_value = %s, "
                    "updated_by = %s, updated_at = NOW() WHERE setting_key = %s",
                    (str(getattr(changes, key)), admin["user_id"], key),
                )
            for rule in changes.pairing:
                cursor.execute(
                    "UPDATE pairing_rules SET allowed = %s, updated_by = %s, "
                    "updated_at = NOW() WHERE rule_id = %s",
                    (rule.allowed, admin["user_id"], rule.rule_id),
                )
            saved = _read_settings(cursor)
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    decision_module = request.app.state.decision_module
    if decision_module.is_available:
        decision_module.apply_settings(
            {key: str(saved[key]) for key in TIMING_KEYS if key in saved}
        )
        decision_module.update_pairing_rules(saved["_rules"])
    return {"message": "Settings saved"}
