# SentinelAI — AI-Powered Live CCTV Video Surveillance & Anomaly Detection Platform

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green.svg)
![React](https://img.shields.io/badge/React-18-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)
![License](https://img.shields.io/badge/License-MIT-brightgreen)

> An enterprise-grade, real-time CCTV video surveillance and anomaly detection system featuring **YOLOv8** object detection, **ByteTrack** multi-object tracking, custom polygon zone rule engines (intrusion & loitering), WebSocket instant alert streaming, live MJPEG feeds, and an interactive **React + Vite** dashboard.

---

## Screenshots

> Captured locally with a synthetic demo frame and demo incidents posted through the app's own ingestion APIs — the YOLO/ByteTrack pipeline was not running and no real camera was used.

![SentinelAI dashboard](screenshots/dashboard.png)
*Dashboard with synthetic demo frame, incident counters and events-per-hour chart.*

![Zone configuration](screenshots/zone-editor.png)
*Zone editor with the configured restricted_gate zone and incident feed.*

![Video source](screenshots/video-source.png)
*Video source / camera connection modal (upload, live camera, preset videos).*

![API documentation](screenshots/api-docs.png)
*FastAPI Swagger documentation for the surveillance platform backend.*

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
.
├── .gitignore
├── README.md                           # Master Project Documentation
└── surveillance_platform/              # Core Application Source Code
    ├── detection/                      # YOLOv8 Detector Wrapper
    │   └── detector.py
    ├── tracking/                       # ByteTrack Tracker & Trajectory Stats
    │   ├── tracker.py
    │   └── track_stats.py
    ├── anomaly/                        # Zone Management & Rule Engine
    │   ├── engine.py
    │   └── zone_manager.py
    ├── pipeline/                       # Live Processing Pipeline Loop
    │   └── runner.py
    ├── backend/                        # FastAPI Backend Application
    │   ├── main.py                     # API Routes & WebSocket Controller
    │   ├── database.py                 # Incident Logging & SQLite Storage
    │   └── alert_dispatcher.py         # WebSocket Manager
    ├── frontend/                       # React + Vite Dashboard
    │   ├── src/
    │   │   ├── App.jsx                 # Dashboard UI Component
    │   │   ├── main.jsx
    │   │   └── index.css               # Styling System
    │   ├── package.json
    │   └── vite.config.js
    ├── scripts/                        # Utility & Testing Scripts
    │   ├── generate_test_video.py
    │   ├── generate_realistic_video.py
    │   ├── test_stage1_detection.py
    │   ├── test_stage2_tracking.py
    │   └── test_stage3_anomaly.py
    ├── tests/                          # Automated PyTest Test Suites
    │   └── test_all.py
    ├── docker/                         # Production Dockerfiles
    │   ├── Dockerfile.backend
    │   └── Dockerfile.frontend
    ├── docker-compose.yml              # Container Orchestration
    ├── requirements.txt                # Python Dependencies
    └── .env.example                    # Environment Variables Blueprint
```

---

## 🚀 Quick Start Guide

### Option 1: Local Setup (Without Docker)

#### 1. Prerequisites
- Python 3.10+ installed
- Node.js 18+ and npm installed

#### 2. Install Python Backend & Pipeline Dependencies
```bash
cd surveillance_platform
pip install -r requirements.txt
```

#### 3. Install Frontend Dependencies
```bash
cd surveillance_platform/frontend
npm install
cd ../..
```

#### 4. Generate Sample Video & Test Pipeline Stages
```bash
cd surveillance_platform
# Generate synthetic surveillance video with objects
python scripts/generate_test_video.py

# Run Stage 1 (Detection test output -> data/stage1_output.mp4)
python scripts/test_stage1_detection.py

# Run Stage 2 (Tracking test output -> data/stage2_output.mp4)
python scripts/test_stage2_tracking.py

# Run Stage 3 (Anomaly engine test output -> data/stage3_output.mp4)
python scripts/test_stage3_anomaly.py
```

#### 5. Start Backend Server
```bash
cd surveillance_platform
python backend/main.py
# Backend runs at http://localhost:8000 (API Docs: http://localhost:8000/docs)
```

#### 6. Start React Dashboard
```bash
cd surveillance_platform/frontend
npm run dev
# Dashboard available at http://localhost:5173
```

#### 7. Run Pipeline (Video File or Webcam)
```bash
cd surveillance_platform
# For Video File:
python -m pipeline.runner --source data/sample_video.mp4 --max-frames 0

# For Live Webcam Feed:
python -m pipeline.runner --source 0 --display
```

---

### Option 2: Docker Setup (Full Stack Deployment)

Deploy the entire stack (Backend + Frontend + Processing Pipeline) in isolated containers:

```bash
cd surveillance_platform

# Copy environment variables
cp .env.example .env

# Build and start services
docker-compose up --build
```

- **Dashboard UI**: [http://localhost:5173](http://localhost:5173)
- **FastAPI REST API**: [http://localhost:8000](http://localhost:8000)
- **Interactive Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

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

## 📐 Zone Configuration

Zone definitions can be customized via `data/zones.json` or programmatically:

```json
[
  {
    "name": "restricted_gate",
    "polygon": [
      [209, 90],
      [453, 90],
      [305, 318]
    ],
    "restricted": true,
    "loiter_threshold_s": 8.0,
    "color": [0, 0, 220]
  }
]
```

- `restricted`: `true` causes immediate **INTRUSION** alert upon zone entry.
- `loiter_threshold_s`: Time duration in seconds before triggering a **LOITERING** alert.

---

## 🧪 Testing

Run unit & integration tests using `pytest`:

```bash
cd surveillance_platform
pytest tests/test_all.py -v
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request or open an issue.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
