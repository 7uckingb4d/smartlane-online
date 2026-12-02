"""User profile and administration routes.

The module separates identity data from mutating operations:

* ``GET /api/v1/me`` returns the authenticated caller.
* ``POST /api/v1/users/`` creates an account and requires administrator role.
* ``GET /api/v1/users/`` lists the first ten accounts and requires
  administrator role.

Example administrator requests::

    curl -H "Authorization: Bearer $TOKEN" \
      http://localhost:8000/api/v1/me

    curl -X POST http://localhost:8000/api/v1/users/ \
      -H "Authorization: Bearer $TOKEN" \
      -H "Content-Type: application/json" \
      -d '{"full_name":"Lane Operator","username":"operator","email":"operator@example.com","phone":"...","password":"...","role":"OPERATOR","status":"ACTIVE"}'
"""

from pathlib import Path
from uuid import UUID

from typing import Annotated, Any

import psycopg2
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from ..models import UserIn, UserUpdate
from ..schemas.auth import MessageResponse, UserListResponse
from ..schemas.user import UserProfile
from ..core.security import hash_password
from .auth import get_admin_user, get_current_user


router = APIRouter()
# Shared frontend location used for the hidden navigation page.
FRONTEND_PUBLIC_DIR = Path(__file__).resolve().parents[3] / "frontend" / "public"


@router.get("/users", include_in_schema=False)
async def users_page() -> FileResponse:
    """Serve the user-administration HTML page."""
    return FileResponse(FRONTEND_PUBLIC_DIR / "users.html")


@router.get(
    "/api/v1/me",
    response_model=UserProfile,
    tags=["Users"],
    summary="Get the authenticated user",
)
async def get_me(
    current_user: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    """Return the profile for the bearer-authenticated caller.

    The dependency reloads the user row for each request; no separate
    authorization role is required.
    """
    return current_user


@router.post(
    "/api/v1/users/",
    response_model=MessageResponse,
    tags=["Users"],
    summary="Create a user",
)
async def create_user(
    user: UserIn,
    _: Annotated[dict[str, Any], Depends(get_admin_user)],
) -> dict[str, str]:
    """Create a user account.

    Args:
        user: Validated account fields from ``UserIn``.
        _: An administrator identity; it is only used as an authorization gate.

    Raises:
        HTTPException: 400 for duplicate account fields, 500 for a missing
            database connection, or 403 from ``get_admin_user``.

    The password is hashed before insertion; the submitted plain-text password
    is never stored or returned.
    """
    from .. import main as backend_main

    if not backend_main.connection or not backend_main.cursor:
        raise HTTPException(status_code=500)

    password_hash = hash_password(user.password)
    try:
        with backend_main.database_lock:
            try:
                backend_main.cursor.execute(
                    "INSERT INTO users "
                    "(full_name, username, email, phone, password_hash, role, status) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (
                        user.full_name,
                        user.username,
                        "null" if user.email is None else user.email,
                        user.phone,
                        password_hash,
                        user.role,
                        user.status,
                    ),
                )
                backend_main.connection.commit()
            except psycopg2.errors.UniqueViolation:
                backend_main.connection.rollback()
                raise
    except psycopg2.errors.UniqueViolation:
        raise HTTPException(
            400,
            "An account with the same username, email, or phone number already exists.",
        )
    return {"message": "User created successfully"}


@router.get(
    "/api/v1/users/",
    response_model=UserListResponse,
    tags=["Users"],
    summary="List users",
)
async def get_users(
    _: Annotated[dict[str, Any], Depends(get_admin_user)],
) -> dict[str, Any]:
    """List up to ten user records for administrator clients.

    Example:
        GET /api/v1/users/
        Authorization: Bearer <administrator-token>

    The response shape is ``{"data": [...]}``.  Database availability failure
    is reported as HTTP 503 instead of an empty successful list.
    """
    from .. import main as backend_main

    if backend_main.connection and backend_main.cursor:
        with backend_main.database_lock:
            backend_main.cursor.execute(
                "SELECT user_id, full_name, username, email, phone, role, status, "
                "last_login, created_at, updated_at FROM users LIMIT 10"
            )
            data = backend_main.cursor.fetchall()
        return {"data": data}
    raise HTTPException(status_code=503, detail="Database unavailable.")


@router.patch(
    "/api/v1/users/{user_id}",
    response_model=MessageResponse,
    tags=["Users"],
    summary="Update a user",
)
async def update_user(
    user_id: UUID,
    changes: UserUpdate,
    _: Annotated[dict[str, Any], Depends(get_admin_user)],
) -> dict[str, str]:
    """Update the supplied fields of a user account (administrators only)."""
    from .. import main as backend_main

    fields = changes.model_dump(exclude_none=True)
    if not fields:
        raise HTTPException(400, "No changes supplied.")
    if not backend_main.connection or not backend_main.cursor:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    assignments = ", ".join(f"{column} = %s" for column in fields)
    try:
        with backend_main.database_lock:
            try:
                backend_main.cursor.execute(
                    f"UPDATE users SET {assignments}, updated_at = NOW() "
                    "WHERE user_id = %s",
                    (*fields.values(), str(user_id)),
                )
                updated = backend_main.cursor.rowcount
                backend_main.connection.commit()
            except Exception:
                backend_main.connection.rollback()
                raise
    except psycopg2.errors.UniqueViolation:
        raise HTTPException(
            400,
            "An account with the same username, email, or phone number already exists.",
        )
    if not updated:
        raise HTTPException(404, "User not found.")
    return {"message": "User updated successfully"}


@router.delete(
    "/api/v1/users/{user_id}",
    response_model=MessageResponse,
    tags=["Users"],
    summary="Delete a user",
)
async def delete_user(
    user_id: UUID,
    _: Annotated[dict[str, Any], Depends(get_admin_user)],
) -> dict[str, str]:
    """Delete a user account (administrators only)."""
    from .. import main as backend_main

    if not backend_main.connection or not backend_main.cursor:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    with backend_main.database_lock:
        try:
            backend_main.cursor.execute(
                "DELETE FROM users WHERE user_id = %s", (str(user_id),)
            )
            deleted = backend_main.cursor.rowcount
            backend_main.connection.commit()
        except Exception:
            backend_main.connection.rollback()
            raise
    if not deleted:
        raise HTTPException(404, "User not found.")
    return {"message": "User deleted successfully"}
