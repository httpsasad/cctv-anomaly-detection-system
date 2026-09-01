# SentinelAI — AI-Powered Live CCTV Video Surveillance & Anomaly Detection Platform

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green.svg)
![React](https://img.shields.io/badge/React-18-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)
![License](https://img.shields.io/badge/License-MIT-brightgreen)

> An enterprise-grade, real-time CCTV video surveillance and anomaly detection system featuring **YOLOv8** object detection, **ByteTrack** multi-object tracking, custom polygon zone rule engines (intrusion & loitering), WebSocket instant alert streaming, live MJPEG feeds, and an interactive **React + Vite** dashboard.

---

## 📸 Key Features

- 🎯 **Real-time Object Detection**: Integrated with **YOLOv8** (Ultralytics) for high-accuracy person and object detection with configurable confidence thresholds.
- 🆔 **Persistent Object Tracking**: Implements **ByteTrack** to maintain persistent object IDs across video frames even during brief occlusions.
- 🚨 **Zone Anomaly Engine**:
  - **Intrusion Detection**: Triggers immediate alerts when tracked targets enter defined restricted polygon zones.
  - **Loitering Detection**: Monitors targets remaining inside designated zones longer than a configurable time threshold (`loiter_threshold_s`).
- ⚡ **Real-Time Alert Dispatcher**: Broadcasts alerts instantaneously over low-latency **WebSockets** (`/ws/alerts`) to all connected dashboard instances.
- 📹 **MJPEG Video Streaming**: Live annotated video stream broadcast directly via high-performance FastAPI `/stream/feed` endpoint.
- 📊 **Analytics & Incident Management**:
  - Store incident logs with timestamps, snapshots, and target metadata in **SQLite** (PostgreSQL-compatible).
  - Hourly event trend analysis and interactive summary charts using **Recharts**.
  - One-click **CSV Report Export** (`/incidents/export/csv`).
- 🎛️ **Dashboard Pipeline Control**: Start, stop, or upload video files directly from the React UI to run real-time inference seamlessly.
- 🐳 **Docker Containerized**: Fully containerized using `docker-compose` for single-command deployment.

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             SentinelAI Platform Pipeline                          │
│                                                                                  │
│   Video Source (Webcam / File / RTSP Stream)                                     │
│         │                                                                        │
│         ▼                                                                        │
│   ┌─────────────┐    ┌─────────────────────┐    ┌───────────────────────────┐    │
│   │   YOLOv8    │───▶│      ByteTrack      │───▶│      Anomaly Engine       │    │
│   │ Detection   │    │  Persistent Tracking│    │ (Intrusion & Loitering)   │    │
│   └─────────────┘    └─────────────────────┘    └─────────────┬─────────────┘    │
│                                                               │                  │
│                                           ┌───────────────────┘                  │
│                                           ▼                                      │
│                               ┌──────────────────────┐                           │
│                               │   Alert Dispatcher   │                           │
│                               │ POST /pipeline/event │                           │
│                               └───────────┬──────────┘                           │
│                                           │                                      │
│                  ┌────────────────────────┼────────────────────────┐             │
│                  ▼                        ▼                        ▼             │
│          ┌──────────────┐         ┌──────────────┐        ┌─────────────────┐    │
│          │  SQLite DB   │         │  WebSocket   │        │  MJPEG Buffer   │    │
│          │ (Incidents)  │         │  /ws/alerts  │        │  /stream/feed   │    │
│          └──────────────┘         └───────┬──────┘        └────────┬────────┘    │
│                                           │                        │             │
│                                           ▼                        ▼             │
│                                  ┌─────────────────────────────────────┐         │
│                                  │      React + Vite Dashboard         │         │
│                                  │  ┌───────────────┐ ┌─────────────┐  │         │
│                                  │  │ MJPEG Feed    │ │ Live Alerts │  │         │
│                                  │  └───────────────┘ └─────────────┘  │         │
│                                  │  ┌───────────────────────────────┐  │         │
│                                  │  │ Analytics & Telemetry Charts  │  │         │
│                                  │  └───────────────────────────────┘  │         │
│                                  └─────────────────────────────────────┘         │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
surveillance_platform/
├── detection/          # YOLOv8 detector wrapper
│   └── detector.py
├── tracking/           # ByteTrack tracker wrapper + trajectory stats
│   ├── tracker.py
│   └── track_stats.py
├── anomaly/            # Rule-based anomaly engine & zone manager
│   ├── engine.py
│   └── zone_manager.py
├── pipeline/           # Main video processing loop
│   └── runner.py
├── backend/            # FastAPI REST & WebSocket app
│   ├── main.py
│   ├── database.py
│   └── alert_dispatcher.py
├── frontend/           # React + Vite dashboard
│   └── src/
│       ├── App.jsx
│       └── index.css
├── scripts/            # Utility and testing scripts
│   ├── generate_test_video.py
│   ├── generate_realistic_video.py
│   ├── test_stage1_detection.py
│   ├── test_stage2_tracking.py
│   └── test_stage3_anomaly.py
├── tests/              # PyTest test cases
│   └── test_all.py
├── docker/             # Container Dockerfiles
├── data/               # Created at runtime (DB, snapshots, videos, zones.json)
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start Guide

### Option 1: Local Setup (Without Docker)

#### 1. Install Backend Dependencies
```bash
cd surveillance_platform
pip install -r requirements.txt
```

#### 2. Install Frontend Dependencies
```bash
cd frontend
npm install
cd ..
```

#### 3. Generate Test Video & Run Pipeline Tests
```bash
# Generate synthetic surveillance video with objects
python scripts/generate_test_video.py

# Run Stage 1 (Detection test output -> data/stage1_output.mp4)
python scripts/test_stage1_detection.py

# Run Stage 2 (Tracking test output -> data/stage2_output.mp4)
python scripts/test_stage2_tracking.py

# Run Stage 3 (Anomaly engine test output -> data/stage3_output.mp4)
python scripts/test_stage3_anomaly.py
```

#### 4. Start Backend Server
```bash
python backend/main.py
# Server running at http://localhost:8000
```

#### 5. Start React Dashboard
```bash
cd frontend
npm run dev
# Dashboard running at http://localhost:5173
```

#### 6. Start Pipeline
```bash
# Process video file:
python -m pipeline.runner --source data/sample_video.mp4 --max-frames 0

# Or process webcam feed:
python -m pipeline.runner --source 0 --display
```

---

### Option 2: Docker Setup (Full Stack Deployment)

```bash
# Copy env file
cp .env.example .env

# Build & run containers
docker-compose up --build
```

- **Dashboard UI**: [http://localhost:5173](http://localhost:5173)
- **API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🔌 API Reference Table

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check & system status |
| `GET` | `/pipeline/status` | Current processing status & telemetry |
| `POST` | `/pipeline/start` | Start pipeline on a video source or webcam |
| `POST` | `/pipeline/stop` | Terminate running background pipeline process |
| `POST` | `/pipeline/upload` | Upload video file & auto-trigger pipeline |
| `GET` | `/incidents` | Fetch recorded anomaly incidents (filterable) |
| `DELETE`| `/incidents/{id}` | Remove specific incident log |
| `GET` | `/incidents/export/csv` | Download CSV analytics report |
| `GET` | `/analytics/hourly` | Fetch hourly event histogram metrics |
| `GET` | `/analytics/summary` | Get aggregated system incident metrics |
| `GET` | `/zones` | Retrieve all configured detection zones |
| `POST` | `/zones` | Register new detection zone |
| `DELETE`| `/zones/{name}` | Remove zone configuration |
| `POST` | `/stream/frame` | Ingest frame from pipeline runner |
| `GET` | `/stream/feed` | Live MJPEG video stream feed |
| `WS` | `/ws/alerts` | Real-time alert broadcast channel |

---

## 📜 License

Distributed under the MIT License.
