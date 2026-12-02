"""Application entry point for the SmartLane backend.

This module creates the FastAPI application, opens the PostgreSQL connection,
registers API and page routers, and serves the static frontend.  It is loaded
by ASGI servers with ``backend.app.main:app`` (for example, ``fastapi dev
backend/app/main.py``).

Startup and request flow
------------------------
1. Environment variables are loaded from ``.env``.
2. Loguru is configured to write debug and higher-severity logs to stdout.
3. ``database.main()`` establishes the shared database connection.
4. Routers from :mod:`backend.app.routers` are attached to ``app``.
5. The built frontend is mounted last, allowing explicit API and page routes
   to take precedence over static files.

Example
-------
Run the development server from the repository root::

    fastapi dev backend/app/main.py

The interactive OpenAPI description is then available at
``http://127.0.0.1:8000/docs``.
"""

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from loguru import logger
from psycopg2.extras import RealDictCursor

from . import database
from .logic.decision import DecisionModule
from .logic.signal_controller import SignalController
from .routers.auth import (
    authenticate_user,
    get_admin_user,
    get_current_user,
    router as auth_router,
)
from .routers.dashboard import router as dashboard_router
from .routers.detection_events import router as detection_events_router
from .routers.live_control import router as live_control_router
from .routers.reports import router as reports_router
from .routers.settings import router as settings_router
from .routers.users import router as users_router
from .routers.vision import (
    build_camera_slots_response,
    get_camera_repository,
    get_vision_worker_client,
    reconcile_camera_state,
    router as vision_router,
)
from .routers.capture import router as capture_router
from .vision.browser_capture import BrowserCaptureRunner
from .services.detection_event_consumer import DetectionEventConsumer
from .services.detection_event_repository import DetectionEventRepository
from .services.vehicle_wait_service import (
    VehicleWaitConsumer,
    VehicleWaitRepository,
    VehicleWaitTracker,
)
from .services.vision_worker_client import (
    VisionWorkerClient,
    VisionWorkerConfigurationError,
)


# Loading environment variables before creating services ensures that
# configuration read by database and security helpers sees .env values.
load_dotenv()
logger.remove()
logger.add(sys.stdout, level="DEBUG")


def _browser_capture_mode_enabled() -> bool:
    """Whether frames are pushed from testers' browsers instead of a local
    OpenCV-backed vision worker. See ``backend/app/vision/browser_capture.py``.
    """
    return os.getenv("VISION_CAPTURE_MODE", "worker").strip().casefold() == "browser"


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    consumer_tasks: list[asyncio.Task[None]] = []
    # The pull/ack detection-event pipeline below talks to a loopback vision
    # worker; browser capture mode processes frames synchronously instead,
    # so there is nothing for it to poll.
    if connection is not None and cursor is not None and not _browser_capture_mode_enabled():
        if not os.getenv("VISION_WORKER_TOKEN", "").strip():
            logger.error(
                "Detection event ingestion and vehicle-wait capture are not "
                "running because "
                "VISION_WORKER_TOKEN is not configured."
            )
        else:
            try:
                client = VisionWorkerClient()
            except VisionWorkerConfigurationError as error:
                logger.error(
                    "Detection event ingestion and vehicle-wait capture are "
                    "not running: {}",
                    error,
                )
            else:
                consumer = DetectionEventConsumer(
                    client,
                    DetectionEventRepository(
                        connection,
                        cursor,
                        database_lock,
                    ),
                )
                consumer_task = asyncio.create_task(
                    consumer.run(),
                    name="detection-event-consumer",
                )
                wait_consumer = VehicleWaitConsumer(
                    client,
                    application.state.decision_module,
                    application.state.signal_controller,
                    VehicleWaitTracker(),
                    VehicleWaitRepository(
                        connection,
                        cursor,
                        database_lock,
                    ),
                )
                wait_task = asyncio.create_task(
                    wait_consumer.run(),
                    name="vehicle-wait-consumer",
                )
                consumer_tasks.extend((consumer_task, wait_task))
                application.state.detection_event_consumer = consumer
                application.state.vehicle_wait_consumer = wait_consumer
    try:
        yield
    finally:
        runner = getattr(application.state, "browser_capture_runner", None)
        if runner is not None:
            runner.stop()
        for task in consumer_tasks:
            task.cancel()
        for task in consumer_tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title="SmartLane Backend API",
    description="Administrative, authentication, and vision-control API for SmartLane.",
    version="1.0.0",
    lifespan=lifespan,
)

# Shared resources are intentionally created once in this module and reused by
# FastAPI dependencies and authentication helpers.  A lock protects cursor
# operations because psycopg2 connections and cursors are not thread-safe.
connection = database.main()
FRONTEND_PUBLIC_DIR: Path = Path(__file__).resolve().parents[2] / "frontend" / "public"
cursor: Any | None = None
database_lock = RLock()

if connection:
    cursor = connection.cursor(cursor_factory=RealDictCursor)
    try:
        decision_module = DecisionModule.load(connection, cursor, database_lock)
    except Exception:
        logger.exception(
            "Could not load decision configuration; the live decision feed "
            "will remain unavailable until the backend restarts."
        )
        decision_module = DecisionModule.unavailable()
else:
    logger.error(
        "Could not load decision configuration because the database is "
        "unavailable; the live decision feed will remain unavailable until "
        "the backend restarts."
    )
    decision_module = DecisionModule.unavailable()

app.state.decision_module = decision_module
app.state.signal_controller = SignalController(
    connection,
    cursor,
    database_lock,
    decision_module.current_queue_counts,
)

app.state.browser_capture_runner = None
if _browser_capture_mode_enabled():
    browser_capture_runner = BrowserCaptureRunner()
    try:
        browser_capture_runner.start()
    except Exception:
        logger.exception(
            "Could not start the browser capture runner; POST "
            "/api/v1/capture/frame will remain unavailable until the backend restarts."
        )
    else:
        app.state.browser_capture_runner = browser_capture_runner
        logger.info("Browser capture mode is enabled: vision processing runs in-process.")

app.include_router(auth_router)
app.include_router(users_router)
app.include_router(vision_router)
app.include_router(dashboard_router)
app.include_router(detection_events_router)
app.include_router(live_control_router)
app.include_router(reports_router)
app.include_router(settings_router)
app.include_router(capture_router)

app.mount("/", StaticFiles(directory=FRONTEND_PUBLIC_DIR, html=True), name="frontend")
