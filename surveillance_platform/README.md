# SentinelAI — AI-Powered Video Surveillance & Anomaly Detection Platform

> Real-time person detection, persistent object tracking, zone-based anomaly detection, WebSocket alerts, and a live analytics dashboard.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          SentinelAI Pipeline                        │
│                                                                     │
│  Video Source                                                       │
│  (file / webcam / RTSP)                                             │
│       │                                                             │
│       ▼                                                             │
│  ┌─────────────┐    ┌──────────────────┐    ┌──────────────────┐   │
│  │  YOLOv8n    │───▶│  ByteTrack       │───▶│  Anomaly Engine  │   │
│  │  Detection  │    │  (persist IDs)   │    │  Rule Engine     │   │
│  └─────────────┘    └──────────────────┘    └────────┬─────────┘   │
│                                                      │             │
│                              ┌───────────────────────┘             │
│                              ▼                                     │
│                    ┌─────────────────────┐                         │
│                    │  Alert Dispatcher   │                         │
│                    │  POST /pipeline/event│                         │
│                    └──────────┬──────────┘                         │
│                               │                                     │
│              ┌────────────────┼────────────────┐                   │
│              ▼                ▼                ▼                   │
│      ┌──────────────┐  ┌───────────┐  ┌───────────────┐           │
│      │ SQLite DB    │  │ WebSocket │  │  MJPEG Buffer │           │
│      │ (incidents)  │  │ /ws/alerts│  │ /stream/feed  │           │
│      └──────────────┘  └─────┬─────┘  └───────┬───────┘           │
│                               │                │                   │
│                               ▼                ▼                   │
│                      ┌─────────────────────────────┐               │
│                      │     React Dashboard          │               │
│                      │  ┌──────────┐ ┌──────────┐  │               │
│                      │  │Live Feed │ │Incident  │  │               │
│                      │  │ (MJPEG)  │ │  Feed    │  │               │
│                      │  └──────────┘ └──────────┘  │               │
│                      │  ┌──────────────────────┐   │               │
│                      │  │  Analytics Chart     │   │               │
│                      │  └──────────────────────┘   │               │
│                      └─────────────────────────────┘               │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology | Notes |
|---|---|---|
| Detection | YOLOv8n (Ultralytics) | CPU default; swap for GPU with `DEVICE=cuda` |
| Tracking | ByteTrack (built into Ultralytics) | `persist=True`, swappable for DeepSORT |
| Anomaly | Rule-based engine | Zone polygons + time thresholds |
| Backend | FastAPI + Uvicorn | REST + WebSocket + MJPEG |
| Database | **SQLite** | Zero-infrastructure; PostgreSQL-ready (change conn string) |
| Frontend | React (Vite) + Recharts | Live feed, incident feed, analytics |
| Container | Docker + docker-compose | One-command startup |

> **Why SQLite?** The environment has Python 3.14 available but no PostgreSQL server running. SQLite requires zero infrastructure and the schema is identical — migrating to PostgreSQL only requires changing the connection string and installing `psycopg2`.

---

## Quick Start (local, no Docker)

### 1. Install dependencies

```bash
cd surveillance_platform
pip install -r requirements.txt
```

### 2. Generate the test video

```bash
python scripts/generate_test_video.py
# → data/sample_video.mp4
```

### 3. Run Stage 1 — Detection only (verify it works)

```bash
python scripts/test_stage1_detection.py
# → data/stage1_output.mp4  (annotated with bounding boxes)
```

### 4. Start the backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Start the pipeline

```bash
python -m pipeline.runner --source data/sample_video.mp4 --max-frames 0
# For webcam:
python -m pipeline.runner --source 0 --display
```

### 6. Start the frontend

```bash
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

---

## Docker (full stack)

```bash
# Copy env file
cp .env.example .env

# Build & run everything
docker-compose up --build

# Dashboard: http://localhost:5173
# API docs:  http://localhost:8000/docs
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| GET | `/incidents` | List incidents (filters: `event_type`, `since`, `until`, `limit`) |
| GET | `/analytics/hourly` | Hourly event counts (param: `hours`) |
| POST | `/pipeline/event` | Ingest an anomaly event from the pipeline |
| POST | `/stream/frame` | Pipeline uploads annotated frame (base64 JPEG) |
| GET | `/stream/feed` | MJPEG stream for dashboard |
| WS | `/ws/alerts` | Real-time WebSocket alert stream |

---

## Zone Configuration

Edit `pipeline/runner.py` → `_default_zones()` to define your zones:

```python
Zone(
    name="restricted_area",
    polygon=[(100, 50), (400, 50), (400, 300), (100, 300)],
    restricted=True,           # triggers INTRUSION on first entry
    loiter_threshold_s=8.0,    # triggers LOITERING after 8 seconds
    color=(0, 0, 220),
)
```

---

## Project Structure

```
surveillance_platform/
├── detection/          # YOLOv8 detector wrapper
│   └── detector.py
├── tracking/           # ByteTrack tracker wrapper + trails
│   └── tracker.py
├── anomaly/            # Rule-based anomaly engine
│   └── engine.py
├── pipeline/           # Main processing loop
│   └── runner.py
├── backend/            # FastAPI app
│   ├── main.py
│   ├── database.py
│   └── alert_dispatcher.py
├── frontend/           # React + Vite dashboard
│   └── src/
│       ├── App.jsx
│       └── index.css
├── scripts/            # Test & utility scripts
│   ├── generate_test_video.py
│   └── test_stage1_detection.py
├── docker/             # Dockerfiles
├── data/               # Created at runtime (DB, snapshots, videos)
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## How It Works

1. **Detection** — Each video frame is passed to YOLOv8n which returns bounding boxes with class labels and confidence scores.

2. **Tracking** — ByteTrack assigns a persistent integer ID to each detection across frames by matching bounding-box IoU and motion predictions. IDs survive brief occlusions.

3. **Anomaly Engine** — For each frame, the engine checks whether any tracked object's centre pixel falls inside a registered zone polygon (`cv2.pointPolygonTest`). On first entry into a restricted zone → `INTRUSION`. After `loiter_threshold_s` continuous seconds in any zone → `LOITERING`.

4. **Alert & Log** — The pipeline POSTs each event to FastAPI (`/pipeline/event`), which saves it to SQLite and broadcasts it over the WebSocket channel (`/ws/alerts`).

5. **Dashboard** — React subscribes to the WebSocket for live events, polls `/incidents` and `/analytics/hourly` every 15 seconds, and renders the MJPEG feed from `/stream/feed`.

---

## Extending the System

- **Swap tracker** — Replace `ObjectTracker` with a DeepSORT wrapper; expose the same `track(frame) → List[TrackedObject]` interface.
- **ML anomaly** — Subclass `AnomalyEngine` and override `evaluate()` with a learned classifier.
- **Multiple cameras** — Run one `PipelineRunner` per camera with unique `SOURCE_ID`; all post to the same backend.
- **PostgreSQL** — Change `IncidentDB` connection string; install `psycopg2-binary`.
- **Re-ID across cameras** — Stub is architecturally ready; a full implementation would need a Re-ID feature extractor (e.g., OSNet) to match appearance embeddings across camera feeds.
