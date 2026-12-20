# Crowd Management System

Real-time crowd safety monitoring built for **AWS Winter Hacks** (17–20 Dec 2026).

Crowd disasters rarely happen without warning - density builds gradually, in one
corner of a ground or one end of a platform, while the people watching cameras
are looking somewhere else. This system watches every frame: it counts people,
tracks where they cluster, and raises an alert when overcrowding is *sustained*,
not just a momentary spike.

## What it does

- **Person detection & tracking** - YOLO26m fine-tuned on the CrowdHuman dataset
  (~3,500 images, ~99.5k person annotations), with ByteTrack keeping identities
  stable across frames. Off-the-shelf detectors miss heavily-overlapped people in
  dense crowds; fine-tuning fixed most of that (see benchmarks below).
- **Live surveillance view** - MJPEG stream with a running headcount, a density
  classification, and a Gaussian thermal heatmap so congestion hotspots are
  visible at a glance. A 6×6 grid overlay lets an operator magnify any cell to
  inspect a hotspot up close.
- **Video Processing Studio** - upload recorded footage (up to 250 MB) for batch
  analysis with frame/FPS/ETA telemetry; output is transcoded to web-playable
  H.264 with annotations burned in.
- **Alert engine** - an alert fires only when the headcount stays above the
  safety threshold for at least 3 continuous seconds, with a 30-second cooldown
  between alerts, so operators get signal instead of false-alarm spam. Each
  alert captures an annotated snapshot, sounds a siren, and dispatches
  notifications (webhook to Slack/Discord/Teams, plus Amazon SNS - below).
  Incidents are kept in a history log with one-click acknowledgment, and a
  built-in drill simulator lets a team rehearse the response flow.
- **Analytics dashboard** - density trends and incident breakdowns in Chart.js,
  pushed live over WebSocket/SSE, with CSV export for post-event review.
- **Access control** - role-based accounts with JWT auth, and face blurring on
  stored imagery for privacy.

## Benchmarks

Measured on 150 CrowdHuman validation images (RTX 4050), stock model vs ours:

| Metric | Stock YOLO26m | Fine-tuned (ours) |
|---|---|---|
| Detection mAP@0.50 | 53.67% | **87.28%** |
| Count MAE | 9.59 people | **5.27 people** |
| Count RMSE | 23.08 | **13.67** |
| Precision / Recall | 64.9% / 50.0% | **87.9% / 78.4%** |

## AWS integration

The system runs fully locally with no AWS account, and lights up three AWS
services when credentials are configured:

- **Amazon S3** - incident snapshots and processed videos are uploaded to S3 and
  linked from the incident history via presigned URLs, so evidence is durable
  and shareable beyond the machine that captured it.
- **Amazon SNS** - every sustained-overcrowding alert also publishes to an SNS
  topic, putting the alert on a responder's phone/email immediately, alongside
  the webhook channel.
- **Amazon Bedrock** - generates a plain-language incident summary from the
  alert log for the post-event report.

Configuration is via environment variables (see `.env.example`); keys are never
committed to the repo. If AWS isn't configured, every call degrades gracefully
and the local flow is unaffected.

## Tech stack

FastAPI + Uvicorn · PyTorch · Ultralytics YOLO26m + ByteTrack · OpenCV ·
SQLite · Bootstrap 5 · Chart.js · WebSockets/SSE · pytest ·
Amazon S3, SNS, Bedrock (boto3)

## Run it

```bash
git clone https://github.com/DHRUV-1-star/winter_hacks.git
cd winter_hacks
uv sync
uv run uvicorn app:app --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000.

To enable the AWS features, copy `.env.example` to `.env` and fill in
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `S3_BUCKET`, `SNS_TOPIC_ARN`,
and `BEDROCK_MODEL_ID` (region defaults to `ap-south-1` via `AWS_REGION`).

## Tests

41 automated tests cover the alert logic, analytics, and API surface:

```bash
uv run pytest
```

## Team

- Parth     - Team Leader
- Dhruv     - Team member
- Pranshvi  - Team member
- Het       - Team member
 
## Acknowledgements

Inspired by existing open-source crowd-management approaches; the implementation
in this repository was built by our team during Winter Hacks. Model training
used the [CrowdHuman](https://www.crowdhuman.org/) dataset.
