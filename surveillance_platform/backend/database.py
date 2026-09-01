"""
backend/database.py
-------------------
SQLite-based incident store.

Design notes:
  - SQLite is used here (instead of PostgreSQL) because it requires zero
    infrastructure — no Docker sidecar needed for a first demo.
  - Schema is intentionally simple; migration to PostgreSQL only requires
    changing the connection string and swapping sqlite3 for psycopg2 or
    asyncpg.
  - All DB access is synchronous but wrapped in a thread-pool executor by
    FastAPI so it doesn't block the async event loop.

Schema
------
  incidents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     REAL     NOT NULL,   -- Unix epoch (float)
    source_id     TEXT     NOT NULL,   -- camera/file identifier
    object_id     INTEGER  NOT NULL,   -- tracker track_id
    event_type    TEXT     NOT NULL,   -- INTRUSION | LOITERING | …
    zone_name     TEXT,
    class_name    TEXT,
    snapshot_path TEXT,               -- path to saved JPEG crop
    metadata      TEXT                -- JSON blob for extra fields
  )
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Default DB location — can be overridden via config
DEFAULT_DB_PATH = Path(__file__).parent.parent / "data" / "incidents.db"


class IncidentDB:
    """Thin SQLite wrapper for the incidents table."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        logger.info("IncidentDB ready at %s", self.db_path)

    # ------------------------------------------------------------------
    # Schema initialisation
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS incidents (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp     REAL    NOT NULL,
                    source_id     TEXT    NOT NULL,
                    object_id     INTEGER NOT NULL,
                    event_type    TEXT    NOT NULL,
                    zone_name     TEXT,
                    class_name    TEXT,
                    snapshot_path TEXT,
                    metadata      TEXT
                )
            """)
            # Index on timestamp for date-range queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_incidents_ts
                ON incidents (timestamp)
            """)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def log_incident(
        self,
        source_id: str,
        object_id: int,
        event_type: str,
        zone_name: str = "",
        class_name: str = "",
        snapshot_path: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        """
        Insert a new incident row.  Returns the new row's id.
        """
        ts = timestamp or time.time()
        meta_json = json.dumps(metadata or {})
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO incidents
                   (timestamp, source_id, object_id, event_type,
                    zone_name, class_name, snapshot_path, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (ts, source_id, object_id, event_type,
                 zone_name, class_name, snapshot_path, meta_json),
            )
            return cur.lastrowid  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_incidents(
        self,
        event_type: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """
        Query incidents with optional filters.

        since / until : Unix timestamps (float).
        """
        query = "SELECT * FROM incidents WHERE 1=1"
        params: list = []

        if event_type:
            query += " AND event_type = ?"
            params.append(event_type.upper())
        if since is not None:
            query += " AND timestamp >= ?"
            params.append(since)
        if until is not None:
            query += " AND timestamp <= ?"
            params.append(until)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()

        # Parse metadata JSON string back to dict
        result = []
        for r in rows:
            d = dict(r)
            try:
                d["metadata"] = json.loads(d.get("metadata") or "{}")
            except (json.JSONDecodeError, TypeError):
                d["metadata"] = {}
            result.append(d)
        return result

    def get_hourly_counts(self, last_n_hours: int = 24) -> List[Dict[str, Any]]:
        """
        Return incident counts bucketed by hour for the last N hours.
        Useful for the analytics chart on the dashboard.
        """
        since = time.time() - last_n_hours * 3600
        query = """
            SELECT
                CAST(timestamp / 3600 AS INTEGER) * 3600 AS hour_epoch,
                event_type,
                COUNT(*) as count
            FROM incidents
            WHERE timestamp >= ?
            GROUP BY hour_epoch, event_type
            ORDER BY hour_epoch ASC
        """
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, (since,)).fetchall()
        return [dict(r) for r in rows]

    def delete_incident(self, incident_id: int) -> bool:
        """
        Delete an incident by ID.
        Returns True if a row was deleted, False if not found.
        """
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM incidents WHERE id = ?", (incident_id,)
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path))
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

