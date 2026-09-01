"""
backend/alert_dispatcher.py
---------------------------
Manages active WebSocket connections and broadcasts anomaly events to all
connected dashboard clients.

Thread-safety note:
  - FastAPI runs on an asyncio event loop.
  - All methods here are async so they can be awaited from route handlers.
  - We use asyncio.Lock to protect the client set.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Set

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class AlertDispatcher:
    """
    Singleton-style manager for WebSocket broadcast.

    Usage (from FastAPI route):
        dispatcher = AlertDispatcher()

        @app.websocket("/ws/alerts")
        async def ws_endpoint(ws: WebSocket):
            await dispatcher.connect(ws)
            try:
                while True:
                    await ws.receive_text()  # keep alive
            except Exception:
                pass
            finally:
                dispatcher.disconnect(ws)

        # From pipeline thread (via asyncio.run_coroutine_threadsafe):
        await dispatcher.broadcast(event_dict)
    """

    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)
        logger.info("WS client connected | total=%d", len(self._clients))

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)
        logger.info("WS client disconnected | total=%d", len(self._clients))

    async def broadcast(self, payload: dict) -> None:
        """Send `payload` as JSON to all connected clients."""
        if not self._clients:
            return
        message = json.dumps(payload)
        dead: Set[WebSocket] = set()

        async with self._lock:
            clients_snapshot = set(self._clients)

        for ws in clients_snapshot:
            try:
                await ws.send_text(message)
            except Exception as exc:
                logger.debug("WS send failed (%s) — marking dead", exc)
                dead.add(ws)

        if dead:
            async with self._lock:
                self._clients -= dead
