# Crowd Management System (CMS)

Real-time AI Crowd Surveillance, Density Heatmaps, Video Processing Studio, Safety Alerts, and Analytics powered by **Ultralytics YOLO26m** and **FastAPI**.

---

## Overview

The Crowd Management System (CMS) monitors crowd density in public spaces and events using computer vision. It detects and counts people in video feeds using a **CrowdHuman fine-tuned YOLO26m** model, visualizes congestion with Gaussian thermal heatmaps, triggers sustained overcrowding alerts (siren, snapshot capture, and external webhooks), and processes uploaded videos into web-playable H.264 MP4 files.

---

## Features

- **AI Person Detection & Counting (`YOLO26m` + `ByteTrack`):**
  Detects and tracks pedestrians in dense crowd scenes using `runs/detect/yolo26m_crowdhuman/weights/best.pt` (with automatic fallback to `yolo26m.pt`), border-sliver filtering, and collision-free bounding box labels.

- **Live Surveillance Preview (`/live_preview`):**
  Continuous MJPEG video stream (`/video_feed`) with live headcount, density classification, **Gaussian Thermal Heatmap** overlay (`/toggle_heatmap`), and **6x6 Grid Cell Magnification** (`/set_zoom`, `/zoom_feed`).

- **Video Processing Studio (`/video_studio`):**
  Upload `.mp4`, `.avi`, `.mov`, or `.mkv` videos (up to 250 MB) for finite batch analysis with live annotated frame streaming (`/video_processing_feed`), progress telemetry (`Frame X/Y`, `%`, `FPS`, `ETA`), and automatic transcoding to web-playable H.264 (`yuv420p`, `+faststart`) via `imageio-ffmpeg` stored in `static/processed/`.

- **Sustained Overcrowding Alert Engine & Webhooks:**
  Triggers alerts only when headcount meets or exceeds the live threshold for `>= 3.0` continuous seconds (with a 30-second cooldown). Plays a dual-tone Web Audio siren (`660Hz` / `880Hz`), saves annotated snapshots to `snapshots/`, and dispatches non-blocking JSON payloads to Slack, Discord, or Microsoft Teams webhooks.

- **Incident History Drawer & Drill Simulator:**
  Slide-out audit panel displaying timestamped incident snapshots with one-click acknowledgment (`/api/incidents/{id}/acknowledge`), plus an on-demand alert drill simulator (`/api/incidents/simulate`).

- **Crowd Safety Analytics Dashboard (`/analytics`):**
  Interactive **Chart.js** dashboard displaying historical crowd density trends, incident breakdowns, live **WebSocket** (`/ws/events`) and **SSE** (`/api/events/stream`) updates, and RFC 4180 **CSV export** (`/api/export/csv`).

- **Neo-Brutalism UI:**
  High-contrast interface across all views (`/`, `/live_preview`, `/video_studio`, `/analytics`) built with Bootstrap 5, Space Grotesk / Inter / JetBrains Mono typography, rolling digit telemetry, and zero emojis.

---

## Tech Stack

- **Backend:** FastAPI, Uvicorn, Pydantic, Jinja2, `aiosqlite` (SQLite)
- **Cloud (Optional AWS):** `boto3` (Amazon S3 snapshot/video storage, Amazon SNS alerts, Amazon Bedrock incident summaries)
- **AI & Computer Vision:** PyTorch (CUDA 12.4), Ultralytics (`>=8.4.0`, YOLO26m + ByteTrack), OpenCV, NumPy
- **Video Transcoding:** `imageio-ffmpeg` (`libx264`, `yuv420p`, `+faststart`)
- **Frontend:** HTML5, Bootstrap 5.3.3, Chart.js 4.4.2, Web Audio API, WebSockets / SSE
- **Testing & Tooling:** `pytest`, `httpx`, `uv`

---

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/vik05h/crowd-management-system.git
cd crowd-management-system
```

### 2. Install Dependencies
Using `uv`:
```bash
uv sync
```
Or using `pip`:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install "ultralytics>=8.4.0"
```

### 3. Run the Application
```bash
uv run uvicorn app:app --reload --host 0.0.0.0 --port 8000
```
Open your browser at `http://localhost:8000`.

---

## Model Training & Benchmark

The detection model was trained on the **CrowdHuman** benchmark (`dataset/data.yaml`: 3,496 train images, 874 val images, 99,481 full-body person annotations) using `train_crowdhuman_yolo26.py` with anti-overfitting regularization (Early Stopping, Dropout `0.15`, Weight Decay `0.001`, Cosine LR, `freeze=10`).

```bash
# Train YOLO26m on CrowdHuman
uv run python train_crowdhuman_yolo26.py --epochs 50 --batch 12 --workers 4 --freeze 10

# Evaluate trained model vs baseline
uv run python evaluate_crowd_metrics.py --baseline yolo26m.pt --model runs/detect/yolo26m_crowdhuman/weights/best.pt
```

### Benchmark Results (RTX 4050 GPU, 150 Validation Images)

| Metric | Stock YOLO26m | CrowdHuman YOLO26m (50ep) | Improvement |
| :--- | :--- | :--- | :--- |
| **Count R2 Score** | -0.0710 | **0.6246** | **+0.6956** |
| **Count RMSE (people)** | 23.08 | **13.67** | **-40.8% error** |
| **Count MAE (people)** | 9.59 | **5.27** | **-45.0% error** |
| **Detection mAP@0.50** | 53.67% | **87.28%** | **+33.61%** |
| **Detection mAP@0.50:0.95** | 28.18% | **57.17%** | **+28.99%** |
| **Detection Precision** | 64.88% | **87.87%** | **+22.99%** |
| **Detection Recall** | 50.03% | **78.44%** | **+28.41%** |

---

## API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Main Dashboard |
| `/live_preview` | `GET` | Live Surveillance Preview with heatmap, grid zoom, and alerts |
| `/video_studio` | `GET` | Video Processing Studio with batch progress and H.264 player |
| `/analytics` | `GET` | Crowd Safety Analytics dashboard with Chart.js |
| `/video_feed` | `GET` | Real-time MJPEG stream for Live Preview |
| `/camera_stats` | `GET` | Current headcount, density level, threshold, and alert status |
| `/toggle_heatmap` | `GET` / `POST` | Toggle Gaussian thermal heatmap overlay |
| `/set_zoom` | `GET` | Select a 6x6 grid cell for magnification |
| `/zoom_feed` | `GET` | MJPEG stream of the magnified grid cell |
| `/upload` | `POST` | Upload video file (`.mp4`, `.avi`, `.mov`, `.mkv`, max 250 MB) |
| `/video_processing_feed` | `GET` | Real-time MJPEG stream during batch video processing |
| `/api/processing_status` | `GET` | Batch progress (`current_frame`, `total_frames`, `percent`, `fps`, `eta`) |
| `/api/processed_videos` | `GET` | List stored H.264 processed videos |
| `/processed/{filename}` | `GET` | Stream or download processed H.264 video |
| `/api/analytics/summary` | `GET` | Live and historical crowd safety summary |
| `/api/analytics/trends` | `GET` | Historical crowd density time series |
| `/api/export/csv` | `GET` | Export `incidents` or `trends` as RFC 4180 CSV |
| `/api/incidents` | `GET` | List logged security incidents and snapshot URLs |
| `/api/incidents/simulate` | `POST` | Trigger a simulated safety incident drill |
| `/api/incidents/{id}/acknowledge` | `POST` | Acknowledge a security incident |
| `/api/snapshots/{filename}` | `GET` | Retrieve an incident snapshot image |
| `/api/settings` | `GET` | Get current threshold, resolution, and webhook settings |
| `/api/settings/threshold` | `POST` | Update live crowd capacity threshold |
| `/api/settings/imgsz` | `POST` | Switch inference resolution (`640` or `1024`) |
| `/api/settings/webhook` | `POST` | Configure external incident webhook URL (SSRF-validated) |
| `/api/aws/status` | `GET` | Check active AWS integration status (`s3`, `sns`, `bedrock`) |
| `/api/aws/summary` | `POST` | Generate plain-language incident summary via Amazon Bedrock |
| `/ws/events` | `WebSocket` | Real-time telemetry and alert push |
| `/api/events/stream` | `GET` | Server-Sent Events (SSE) fallback stream |

---

## Security & Hardening

- **Upload Protection:** Enforces `.mp4`, `.avi`, `.mov`, `.mkv` extension whitelist, 1 MB chunked streaming, 250 MB size limit, filename sanitization, and `409 Conflict` concurrency locking.
- **SSRF Protection:** Webhook URLs are validated to block loopback (`127.0.0.0/8`, `::1`), private RFC1918 subnets, and cloud metadata endpoints (`169.254.169.254`).
- **Path Traversal Defense:** Strict directory containment on `/api/snapshots/{filename}` and `/processed/{filename}`.
- **CORS Hardening:** `allow_credentials=False` to prevent cross-origin credential leakage.

---

## Running Tests

```bash
uv run pytest tests/ -v
```
