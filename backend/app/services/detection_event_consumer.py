from __future__ import annotations

import asyncio
from typing import Any, Protocol

from loguru import logger

from .detection_event_repository import DetectionEventRepository


class DetectionEventClient(Protocol):
    async def get_pending_detection_events(
        self,
        limit: int = 100,
    ) -> dict[str, Any]:
        ...

    async def acknowledge_detection_events(
        self,
        events: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ...


class DetectionEventConsumer:
    """Poll worker event snapshots and acknowledge only committed revisions."""

    def __init__(
        self,
        client: DetectionEventClient,
        repository: DetectionEventRepository,
        *,
        interval_seconds: float = 1.0,
        batch_size: int = 100,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("Detection event poll interval must be positive.")
        if batch_size <= 0:
            raise ValueError("Detection event batch size must be positive.")
        self.client = client
        self.repository = repository
        self.interval_seconds = interval_seconds
        self.batch_size = batch_size

    async def run(self) -> None:
        while True:
            try:
                await self.consume_once()
            except Exception:
                logger.exception("Detection event ingestion failed; it will retry.")
            await asyncio.sleep(self.interval_seconds)

    async def consume_once(self) -> int:
        response = await self.client.get_pending_detection_events(
            self.batch_size,
        )
        events = response.get("events")
        if not isinstance(events, list):
            raise RuntimeError(
                "The vision worker returned an invalid pending-event payload."
            )
        if not events:
            return 0

        await asyncio.to_thread(self.repository.persist_events, events)
        await self.client.acknowledge_detection_events(
            [
                {
                    "source_event_id": str(event["source_event_id"]),
                    "revision": event["revision"],
                }
                for event in events
            ]
        )
        return len(events)
