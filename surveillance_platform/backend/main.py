"""
backend/main.py  — v2
----------------------
FastAPI application.

Endpoints
---------
  GET    /                      → health + pipeline heartbeat status
  GET    /incidents             → list incidents (filterable)
  DELETE /incidents/{id}        → delete single incident
  GET    /analytics/hourly      → hourly event counts
  GET    /analytics/summary     → total, today, by-type counts
  GET    /zones                 → list configured zones
  POST   /zones                 → add a zone
  DELETE /zones/{name}          → remove zone by name
  POST   /pipeline/event        → ingest anomaly event from pipeline
  WS     /ws/alerts             → real-time WebSocket alert stream
  GET    /stream/feed           → MJPEG annotated video stream
  POST   /stream/frame          → pipeline uploads latest frame
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.alert_dispatcher import AlertDispatcher
from backend.database import IncidentDB

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App & singletons
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Surveillance Platform API",
    description="AI-powered video surveillance & anomaly detection backend.",
    version="1.0.0",
)

# Allow all origins in dev (tighten in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

db         = IncidentDB()
dispatcher = AlertDispatcher()

# Mount static snapshots folder
snapshots_dir = Path("data/snapshots")
snapshots_dir.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(snapshots_dir)), name="snapshots")

# MJPEG frame buffer
_latest_frame_jpeg: Optional[bytes] = None
_frame_lock = asyncio.Lock()

# Pipeline heartbeat — updated every time the pipeline posts a frame
_last_frame_at: float = 0.0

# ---------------------------------------------------------------------------
# Zone store (persisted to data/zones.json)
# ---------------------------------------------------------------------------

ZONE_FILE = Path("data/zones.json")
ZONE_FILE.parent.mkdir(parents=True, exist_ok=True)

def _load_zones() -> List[dict]:
    if ZONE_FILE.exists():
        try:
            return json.loads(ZONE_FILE.read_text())
        except Exception:
            return []
    return []

def _save_zones(zones: List[dict]) -> None:
    ZONE_FILE.write_text(json.dumps(zones, indent=2))

_zones: List[dict] = _load_zones()

# Uploads directory
UPLOADS_DIR = Path("data/uploads")
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Subprocess tracking for live pipeline
_pipeline_proc: Optional[subprocess.Popen] = None
_pipeline_source_info: dict = {"running": False, "source": "", "source_type": "none"}

def _stop_pipeline_proc():
    global _pipeline_proc, _pipeline_source_info
    if _pipeline_proc is not None:
        try:
            _pipeline_proc.terminate()
            _pipeline_proc.wait(timeout=2.0)
        except Exception:
            try:
                _pipeline_proc.kill()
            except Exception:
                pass
        _pipeline_proc = None
    _pipeline_source_info = {"running": False, "source": "", "source_type": "none"}

_telemetry: dict = {"fps": 0.0, "inference_ms": 0.0, "active_count": 0}



class IncidentPayload(BaseModel):
    source_id: str
    object_id: int
    event_type: str
    zone_name: str = ""
    class_name: str = ""
    snapshot_path: str = ""
    timestamp: Optional[float] = None
    metadata: Optional[dict] = None


class FramePayload(BaseModel):
    """Base64-encoded JPEG frame from the pipeline."""
    frame_b64: str
    fps: Optional[float] = None
    inference_ms: Optional[float] = None
    active_count: Optional[int] = None


class ZonePayload(BaseModel):
    name: str
    polygon: List[List[int]]
    restricted: bool = True
    loiter_threshold_s: float = 8.0
    color: List[int] = [0, 0, 220]


class PipelineControlPayload(BaseModel):
    source: str
    source_type: str = "file"  # "file", "webcam", "rtsp"
    allowed_classes: Optional[List[int]] = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["health"])
async def root():
    pipeline_live = (time.time() - _last_frame_at) < 5.0
    return {
        "status": "ok",
        "time": time.time(),
        "pipeline_live": pipeline_live,
        "last_frame_at": _last_frame_at,
        "pipeline_control": _pipeline_source_info,
        "telemetry": _telemetry,
    }


# ---- Pipeline Control & Upload ---------------------------------------------

@app.get("/pipeline/status", tags=["pipeline"])
async def pipeline_status():
    pipeline_live = (time.time() - _last_frame_at) < 5.0
    return {
        "running": _pipeline_source_info["running"] or pipeline_live,
        "source": _pipeline_source_info.get("source", ""),
        "source_type": _pipeline_source_info.get("source_type", ""),
        "last_frame_at": _last_frame_at,
        "telemetry": _telemetry,
    }


@app.post("/pipeline/start", tags=["pipeline"])
async def start_pipeline(payload: PipelineControlPayload):
    global _pipeline_proc, _pipeline_source_info
    _stop_pipeline_proc()

    source = payload.source.strip()
    source_type = payload.source_type.strip().lower()

    if not source:
        raise HTTPException(status_code=400, detail="Source cannot be empty")

    cmd = [sys.executable, "-m", "pipeline.runner", "--source", source, "--max-frames", "0"]
    if payload.allowed_classes:
        class_str = ",".join(str(c) for c in payload.allowed_classes)
        cmd.extend(["--classes", class_str])

    logger.info(f"Starting pipeline subprocess: {' '.join(cmd)}")

    try:
        _pipeline_proc = subprocess.Popen(
            cmd,
            cwd=str(Path(__file__).parent.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _pipeline_source_info = {
            "running": True,
            "source": source,
            "source_type": source_type,
            "pid": _pipeline_proc.pid,
            "allowed_classes": payload.allowed_classes,
        }
        return {"status": "started", "info": _pipeline_source_info}
    except Exception as exc:
        logger.error(f"Failed to start pipeline: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))



@app.post("/pipeline/stop", tags=["pipeline"])
async def stop_pipeline():
    _stop_pipeline_proc()
    return {"status": "stopped"}


@app.post("/pipeline/upload", tags=["pipeline"])
async def upload_video(file: UploadFile = File(...)):
    filename = file.filename or "uploaded_video.mp4"
    save_path = UPLOADS_DIR / filename

    with save_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    source_str = str(save_path)
    # Auto start pipeline on uploaded video
    control_payload = PipelineControlPayload(source=source_str, source_type="file")
    await start_pipeline(control_payload)

    return {
        "status": "uploaded_and_started",
        "filename": filename,
        "path": source_str,
    }



# ---- Incidents -------------------------------------------------------------

@app.get("/incidents", tags=["incidents"])
async def list_incidents(
    event_type: Optional[str] = Query(None, description="Filter by event type"),
    since: Optional[float] = Query(None, description="Unix timestamp lower bound"),
    until: Optional[float] = Query(None, description="Unix timestamp upper bound"),
    limit: int = Query(200, ge=1, le=1000),
):
    rows = db.get_incidents(
        event_type=event_type,
        since=since,
        until=until,
        limit=limit,
    )
    return {"incidents": rows, "count": len(rows)}


@app.delete("/incidents/{incident_id}", tags=["incidents"])
async def delete_incident(incident_id: int):
    deleted = db.delete_incident(incident_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Incident not found")
    return {"status": "deleted", "id": incident_id}


@app.get("/analytics/hourly", tags=["analytics"])
async def hourly_counts(
    hours: int = Query(24, ge=1, le=168),
):
    data = db.get_hourly_counts(last_n_hours=hours)
    return {"data": data, "hours": hours}


@app.get("/analytics/summary", tags=["analytics"])
async def analytics_summary():
    """Quick stats for the dashboard header bar."""
    all_rows   = db.get_incidents(limit=10000)
    today_rows = db.get_incidents(since=time.time() - 86400, limit=10000)
    def _by_type(rows):
        counts = {}
        for r in rows:
            counts[r["event_type"]] = counts.get(r["event_type"], 0) + 1
        return counts
    return {
        "total":         len(all_rows),
        "today":         len(today_rows),
        "by_type":       _by_type(all_rows),
        "today_by_type": _by_type(today_rows),
    }


# ---- Zones -----------------------------------------------------------------

@app.get("/zones", tags=["zones"])
async def list_zones():
    return {"zones": _zones, "count": len(_zones)}


@app.post("/zones", tags=["zones"], status_code=201)
async def create_zone(payload: ZonePayload):
    global _zones
    if any(z["name"] == payload.name for z in _zones):
        raise HTTPException(status_code=409, detail=f"Zone '{payload.name}' already exists")
    zone_dict = payload.model_dump()
    _zones.append(zone_dict)
    _save_zones(_zones)
    return {"status": "created", "zone": zone_dict}


@app.delete("/zones/{zone_name}", tags=["zones"])
async def delete_zone(zone_name: str):
    global _zones
    before = len(_zones)
    _zones = [z for z in _zones if z["name"] != zone_name]
    if len(_zones) == before:
        raise HTTPException(status_code=404, detail=f"Zone '{zone_name}' not found")
    _save_zones(_zones)
    return {"status": "deleted", "name": zone_name}


# ---- Pipeline ingestion ----------------------------------------------------

@app.post("/pipeline/event", tags=["pipeline"], status_code=201)
async def ingest_event(payload: IncidentPayload):
    """
    Called by the local pipeline process to record a new anomaly event.
    Saves to DB then broadcasts over WebSocket to all dashboard clients.
    """
    row_id = db.log_incident(
        source_id=payload.source_id,
        object_id=payload.object_id,
        event_type=payload.event_type,
        zone_name=payload.zone_name,
        class_name=payload.class_name,
        snapshot_path=payload.snapshot_path,
        metadata=payload.metadata,
        timestamp=payload.timestamp,
    )

    event_dict = payload.model_dump()
    event_dict["id"] = row_id
    event_dict["timestamp"] = payload.timestamp or time.time()

    # Non-blocking broadcast — schedule on the running event loop
    asyncio.create_task(dispatcher.broadcast(event_dict))

    return {"id": row_id, "status": "logged"}


@app.get("/incidents/export/csv", tags=["incidents"])
async def export_incidents_csv():
    """Generates and downloads a CSV report of all incidents."""
    import csv
    import io
    rows = db.get_incidents(limit=5000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Timestamp", "Source_ID", "Object_ID", "Event_Type", "Zone_Name", "Class_Name", "Snapshot_Path"])
    for r in rows:
        ts_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r.get("timestamp", 0)))
        writer.writerow([
            r.get("id"), ts_str, r.get("source_id"), r.get("object_id"),
            r.get("event_type"), r.get("zone_name"), r.get("class_name"),
            r.get("snapshot_path", "")
        ])
    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sentinel_incidents_report.csv"}
    )


@app.post("/stream/frame", tags=["pipeline"])
async def receive_frame(payload: FramePayload):
    global _latest_frame_jpeg, _last_frame_at, _telemetry
    try:
        frame_bytes = base64.b64decode(payload.frame_b64)
        async with _frame_lock:
            _latest_frame_jpeg = frame_bytes
            _last_frame_at = time.time()
            if payload.fps is not None:
                _telemetry["fps"] = payload.fps
            if payload.inference_ms is not None:
                _telemetry["inference_ms"] = payload.inference_ms
            if payload.active_count is not None:
                _telemetry["active_count"] = payload.active_count
        return {"status": "ok"}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))



# ---- MJPEG live stream ------------------------------------------------------

@app.get("/stream/feed", tags=["stream"])
async def mjpeg_feed():
    """
    Server-sent MJPEG stream consumed by an <img> tag on the dashboard.
    Yields the latest frame at ~25 fps.
    """

    async def frame_generator():
        while True:
            async with _frame_lock:
                frame = _latest_frame_jpeg
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            await asyncio.sleep(0.04)  # ~25 fps

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ---- WebSocket -------------------------------------------------------------

@app.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket):
    """Real-time anomaly alert stream."""
    await dispatcher.connect(ws)
    try:
        # Keep the connection alive; client can send pings
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        dispatcher.disconnect(ws)


# ---------------------------------------------------------------------------
# Entry point (for direct `python backend/main.py` runs)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("BACKEND_PORT", "8000"))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=False)
