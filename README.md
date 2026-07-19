# siiam — Sports Pose Annotator

Baseball pitching biomechanics analyzer using **YOLO26-pose** keypoint detection and mathematical analysis based on **Diffendaffer et al. (2023)** — *"The Clinician's Guide to Baseball Pitching Biomechanics"* (Sports Health, PMID 35465789).

Upload a video or paste a YouTube URL, draw a floor reference line, and get an annotated video with joint-angle measurements, event timestamps (max knee height, foot contact, max external rotation, ball release), and danger-level warnings.

## Features

- **Video upload + YouTube URL** support via yt-dlp
- **Floor-line picker** — draw a ground-reference line on any frame for stride-length estimation
- **Real-time SSE streaming** — live preview of annotated frames during processing
- **Full-video mode** — produces an `.mp4` overlay with event labels + "DANGER" warnings, plus an interactive report table
- **Single-frame mode** — analyze any single instant by timestamp (useful for quick checks)
- **Four key events** detected automatically:
  - **MKH** — Max knee height (lead-leg lift apex)
  - **FC** — Foot contact / plant (earliest plant detection using bounding-box aspect ratio + floor-line crossing + ankle-y signals)
  - **MER** — Max external rotation (arm-cocked phase)
  - **BR** — Ball release (peak horizontal wrist velocity)
- **17 joint-angle measurements** per event, each with:
  - Measured value, recommended range, status (ok / warning / danger)
  - Biomechanical consequence description from the paper
- **Auto-view detection** — determines if the camera is glove-side or arm-side to correctly label left/right lead arm
- **Jump-to-event buttons** — seek the video directly to MKH / FC / MER / BR

## Measurements

| Measurement | Event | What it assesses |
|---|---|---|
| Lead knee flexion | FC, BR | Landing softness & energy transfer |
| Trail knee flexion | FC, BR | Stride leg drive |
| Elbow flexion | MER | Arm slot / torque |
| Shoulder abduction | MER | Arm position at max external rotation |
| Shoulder horizontal abduction | FC | Scapular loading |
| Max shoulder external rotation | MER | Arm cocking range |
| Lead knee extension | FC→BR | Dynamic stability through delivery |
| Trunk forward tilt | FC | Posture at plant |
| Trunk lateral tilt | FC | Side-bend at plant |
| Pelvis rotation | FC, MER | Hip-shoulder separation |
| Stride length | FC | % of pitcher height |

## Requirements

- Python 3.10+
- `ffmpeg` on PATH (for yt-dlp to merge formats)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the YOLO26-pose model weights and place them at `yolo26n-pose.pt` (or set `YOLO_POSE_MODEL`).

## Run

```bash
uvicorn server:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000).

## Environment variables

| Var | Default | Description |
|---|---|---|
| `YOLO_POSE_MODEL` | `yolo26n-pose.pt` | Ultralytics pose weights path |
| `YOLO_CONF` | `0.5` | Keypoint confidence threshold |
| `YOLO_MAX_FRAMES` | `1500` | Frame cap (0 = unlimited) |
| `YOLO_MAX_SECONDS` | `0` | Time cap in seconds (0 = unlimited) |
| `STREAM_JPEG_QUALITY` | `70` | JPEG quality for SSE stream |
| `STREAM_EVERY_NTH_FRAME` | `1` | Stream every Nth frame |

## Project layout

```
server.py              FastAPI app — routes, SSE streaming, ffmpeg overlay
analysis.py            Keypoint math — event detection, joint angles, danger classification
templates/index.html   Single-page UI — forms, floor-line picker, report tables
requirements.txt       Python dependencies
yolo26n-pose.pt        YOLO26-pose model weights (not tracked in git)
uploads/               Temporary uploaded/downloaded videos (not tracked)
outputs/               Annotated videos & images per job (not tracked)
```

## References

- Diffendaffer et al. (2023). The Clinician's Guide to Baseball Pitching Biomechanics. *Sports Health*, 15(2):274–281. https://doi.org/10.1177/19417381211073840
- Ultralytics YOLO26-pose: https://docs.ultralytics.com/tasks/pose/

## License

MIT
