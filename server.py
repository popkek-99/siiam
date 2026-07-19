import base64
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO
from yt_dlp import YoutubeDL

from analysis import pick_person, analyze_pitch, analyze_single_frame

BASE = Path(__file__).resolve().parent
UPLOADS = BASE / "uploads"
OUTPUTS = BASE / "outputs"
TEMPLATES = BASE / "templates"
for d in (UPLOADS, OUTPUTS):
    d.mkdir(parents=True, exist_ok=True)

MODEL_NAME = os.environ.get("YOLO_POSE_MODEL", "yolo26n-pose.pt")
model = YOLO(MODEL_NAME)

CONF = float(os.environ.get("YOLO_CONF", "0.5"))
MAX_FRAMES = int(os.environ.get("YOLO_MAX_FRAMES", "1500"))
MAX_SECONDS = float(os.environ.get("YOLO_MAX_SECONDS", "0"))
JPEG_QUALITY = int(os.environ.get("STREAM_JPEG_QUALITY", "70"))
STREAM_EVERY = int(os.environ.get("STREAM_EVERY_NTH_FRAME", "1"))

YDL_OPTS = {
    "format": "bestvideo[ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/best[ext=mp4]/best",
    "merge_output_format": "mp4",
    "quiet": True,
    "no_warnings": True,
    "noprogress": True,
}

app = FastAPI(title="Sports Pose Annotator")
templates = Jinja2Templates(directory=str(TEMPLATES))
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS)), name="outputs")


def _cleanup(path: Path) -> None:
    try:
        if path.exists():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    except OSError:
        pass


def _sse(event: str, data: str) -> bytes:
    return f"event: {event}\ndata: {data}\n\n".encode("utf-8")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


def _parse_floor_line(raw: Optional[str]) -> Optional[list]:
    """Parse '{"x1,y1,x2,y2": ...}' or 'x1,y1,x2,y2' or '[[x1,y1],[x2,y2]]'."""
    if not raw:
        return None
    try:
        v = json.loads(raw)
    except Exception:
        # bare "x1,y1,x2,y2"
        parts = raw.split(",")
        if len(parts) == 4:
            try:
                x1, y1, x2, y2 = (float(p) for p in parts)
                return [[x1, y1], [x2, y2]]
            except Exception:
                return None
        return None
    if isinstance(v, dict):
        return None
    if isinstance(v, list):
        if len(v) == 2 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in v):
            return [[float(v[0][0]), float(v[0][1])], [float(v[1][0]), float(v[1][1])]]
        if len(v) == 4:
            return [[float(v[0]), float(v[1])], [float(v[2]), float(v[3])]]
    return None


def _stream_annotate(video_path: Path, job: str, pitcher_height_m: float | None = None,
                     floor_line: Optional[list] = None):
    """Generator yielding SSE events: frame (base64 jpg), done (analysis)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        yield _sse("error", json.dumps({"error": "Cannot open video"}))
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if not width or not height:
        cap.release()
        yield _sse("error", json.dumps({"error": "Invalid video dimensions"}))
        return

    out_dir = OUTPUTS / job
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{job}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    frame_limit = MAX_FRAMES
    if MAX_SECONDS > 0:
        seconds_limit = int(MAX_SECONDS * fps)
        frame_limit = seconds_limit if frame_limit == 0 else min(frame_limit, seconds_limit)

    yield _sse("meta", json.dumps({"fps": fps, "width": width, "height": height, "max_frames": frame_limit}))

    kpts_series: list = []
    bbox_series: list = []
    prev_box = None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_limit and idx >= frame_limit:
                break
            results = model.predict(source=frame, conf=CONF, verbose=False, stream=True)
            r = next(results)
            annotated = r.plot()

            picked = pick_person(r, prev_box, frame_w=width, frame_h=height)
            if picked is not None:
                k, box, _ = picked
                kpts_series.append(k.copy())
                bbox_series.append(box.copy())
                prev_box = box
            else:
                kpts_series.append(None)
                bbox_series.append(None)

            writer.write(annotated)

            # Stream a low-res JPEG every Nth frame to the browser.
            if (idx % max(1, STREAM_EVERY)) == 0:
                preview = annotated
                if width > 960:
                    scale = 960 / width
                    preview = cv2.resize(annotated, (960, int(height * scale)))
                ok_buf, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if ok_buf:
                    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                    yield _sse("frame", b64)

            yield _sse("progress", json.dumps({"frame": idx}))

            idx += 1
    finally:
        cap.release()
        writer.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        yield _sse("error", json.dumps({"error": "Annotated video write failed"}))
        return

    T = len(kpts_series)
    kpts_arr = np.full((T, 17, 3), np.nan, dtype=np.float32)
    bboxes_arr = np.full((T, 4), np.nan, dtype=np.float32)
    for t, k in enumerate(kpts_series):
        if k is not None:
            kpts_arr[t] = k
    for t, b in enumerate(bbox_series):
        if b is not None:
            bboxes_arr[t] = b
    analysis_dict = analyze_pitch(kpts_arr, fps, pitcher_height_m=pitcher_height_m,
                                      floor_line=floor_line, bboxes=bboxes_arr)

    final_url = f"/outputs/{job}/{out_path.name}"
    marked = _overlay_report(out_path, analysis_dict)
    if marked is not None:
        final_url = f"/outputs/{job}/{marked.name}"

    yield _sse("done", json.dumps({"video_url": final_url, "analysis": analysis_dict}))


def _escape_ffmpeg_text(s: str) -> str:
    return s.replace(":", r"\:").replace("'", r"\'").replace("%", r"\%")


def _overlay_report(in_mp4: Path, analysis: dict) -> Path | None:
    """Mark the annotation mp4 with the report overlays:
      - yellow stride line from back ankle @ MKH → lead ankle @ FC
      - red box around the lead ankle at FC
      - bottom banner with event markers (MKH/FC/MER/BR) at their frames
      - "DANGER: <metric>" overlay frames for any measurement in danger status
    """
    events = analysis.get("events", {}) or {}
    fc = events.get("fc", {}).get("frame")
    mkh = events.get("mkh", {}).get("frame")
    mer = events.get("mer", {}).get("frame")
    br = events.get("br", {}).get("frame")

    final = in_mp4.with_name(f"{in_mp4.stem}_marked.mp4")
    filters: list[str] = []

    # Frame markers: simple timestamped label at each event frame
    if mkh is not None:
        filters.append(
            f"drawtext=text='MKH':fontcolor=white:fontsize=42:x=24:y=24:"
            f"box=1:boxcolor=black@0.7:enable='eq(n,{int(mkh)})'"
        )
    if mer is not None:
        filters.append(
            f"drawtext=text='MER':fontcolor=white:fontsize=42:x=24:y=24:"
            f"box=1:boxcolor=black@0.7:enable='eq(n,{int(mer)})'"
        )
    if br is not None:
        filters.append(
            f"drawtext=text='BR':fontcolor=white:fontsize=42:x=24:y=24:"
            f"box=1:boxcolor=black@0.7:enable='eq(n,{int(br)})'"
        )

    # FC is the headline event: red box + label
    if fc is not None:
        text = _escape_ffmpeg_text("FRONT FOOT PLANT (FC)")
        filters.append(
            f"drawtext=text='{text}':fontcolor=red:fontsize=56:"
            f"x=(w-text_w)/2:y=h-90:"
            f"box=1:boxcolor=yellow@0.85:boxborderw=8:"
            f"enable='between(n,{max(0,int(fc)-1)},{int(fc)+1})'"
        )

    # DANGER overlays
    for name, m in (analysis.get("measurements") or {}).items():
        if m.get("status") == "danger":
            label = _escape_ffmpeg_text(f"DANGER: {name}")
            at_frame = fc if fc is not None else 0
            filters.append(
                f"drawtext=text='{label}':fontcolor=red:fontsize=40:"
                f"x=(w-text_w)/2:y=80:"
                f"box=1:boxcolor=black@0.7:enable='between(n,{max(0,int(at_frame)-1)},{int(at_frame)+3})'"
            )

    if not filters:
        return None

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(in_mp4),
        "-vf", ",".join(filters),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        str(final),
    ]
    try:
        subprocess.run(cmd, check=True)
        in_mp4.unlink(missing_ok=True)
        return final
    except Exception:
        return None


@app.post("/predict")
async def predict(video: UploadFile = File(...),
                  pitcher_height: float | None = Form(default=None),
                  floor_line: Optional[str] = Form(default=None)):
    if not video.content_type or not video.content_type.startswith("video/"):
        return JSONResponse({"error": "Please upload a video file."}, status_code=400)

    job = uuid.uuid4().hex
    in_path = UPLOADS / f"{job}_{video.filename}"
    with in_path.open("wb") as f:
        shutil.copyfileobj(video.file, f)

    parsed_fl = _parse_floor_line(floor_line)

    def gen():
        try:
            yield from _stream_annotate(in_path, job, pitcher_height_m=pitcher_height,
                                        floor_line=parsed_fl)
        finally:
            _cleanup(in_path)

    return StreamingResponse(gen(), media_type="text/event-stream")


def _is_youtube(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(h in host for h in ("youtube.com", "youtu.be", "youtube-nocookie.com"))


@app.post("/predict_youtube")
async def predict_youtube(url: str = Form(...),
                          pitcher_height: float | None = Form(default=None),
                          floor_line: Optional[str] = Form(default=None)):
    if not _is_youtube(url):
        return JSONResponse({"error": "Only youtube.com / youtu.be URLs are accepted."}, status_code=400)

    job = uuid.uuid4().hex
    out_template = UPLOADS / f"{job}.mp4"
    parsed_fl = _parse_floor_line(floor_line)

    def gen():
        try:
            opts = {**YDL_OPTS, "outtmpl": str(out_template)}
            with YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            resolved = Path(ydl.prepare_filename(info))
            if not resolved.exists() and not out_template.exists():
                yield _sse("error", json.dumps({"error": "YouTube download failed"}))
                return
            video_path = resolved if resolved.exists() else out_template
            yield from _stream_annotate(video_path, job, pitcher_height_m=pitcher_height,
                                        floor_line=parsed_fl)
        except Exception as exc:
            yield _sse("error", json.dumps({"error": str(exc)}))
        finally:
            for p in UPLOADS.glob(f"{job}.*"):
                _cleanup(p)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/preview_frame")
async def preview_frame(url: str = Form(...), t_sec: float = Form(default=1.0)):
    """Return a JPEG of frame at t_sec for the given YouTube URL — used by the
    frontend to let the user draw the floor line on a real frame before
    submitting the full annotation."""
    if not _is_youtube(url):
        return JSONResponse({"error": "Only youtube.com / youtu.be URLs are accepted."}, status_code=400)
    job = uuid.uuid4().hex
    out_template = UPLOADS / f"{job}.mp4"
    try:
        opts = {**YDL_OPTS, "outtmpl": str(out_template)}
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        resolved = Path(ydl.prepare_filename(info))
        video_path = resolved if resolved.exists() else out_template
        if not video_path.exists():
            return JSONResponse({"error": "YouTube download failed"}, status_code=500)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return JSONResponse({"error": "Cannot open video"}, status_code=500)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t_sec * fps)))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return JSONResponse({"error": "Could not read frame"}, status_code=500)
        ok_buf, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok_buf:
            return JSONResponse({"error": "Could not encode JPEG"}, status_code=500)
        return Response(content=buf.tobytes(), media_type="image/jpeg",
                        headers={"X-Frame-Width": str(width), "X-Frame-Height": str(height),
                                 "X-Frame-Fps": f"{fps:.3f}"})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
    finally:
        for p in UPLOADS.glob(f"{job}.*"):
            _cleanup(p)


def _read_frame_at(video_path: Path, t_sec: float):
    """Seek to t_sec in the given video and return (frame, fps, w, h) or None."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t_sec * fps)))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    return frame, fps, width, height


@app.post("/predict_frame")
async def predict_frame(
    video: UploadFile = File(...),
    t_sec: float = Form(default=0.0),
    floor_line: Optional[str] = Form(default=None),
):
    """Annotate ONE frame at t_sec and return its analysis.

    The user picks exactly which frame to analyze. This bypasses the temporal
    event detection (which needs a sequence) and instead reports the
    instantaneous joint angles for the most-centered, most-confident person.
    """
    if not video.content_type or not (video.content_type.startswith("video/") or video.content_type.startswith("image/")):
        return JSONResponse({"error": "Please upload a video or image file."}, status_code=400)

    job = uuid.uuid4().hex
    is_image = video.content_type.startswith("image/")
    in_path = UPLOADS / f"{job}_{video.filename}"
    try:
        with in_path.open("wb") as f:
            shutil.copyfileobj(video.file, f)

        if is_image:
            frame = cv2.imread(str(in_path))
            if frame is None:
                return JSONResponse({"error": "Could not read image"}, status_code=500)
            fps = 0.0
            width, height = frame.shape[1], frame.shape[0]
        else:
            r = _read_frame_at(in_path, t_sec)
            if r is None:
                return JSONResponse({"error": f"Could not read frame at t={t_sec}s"}, status_code=500)
            frame, fps, width, height = r

        results = model.predict(source=frame, conf=CONF, verbose=False, stream=True)
        r = next(results)
        annotated = r.plot()

        out_dir = OUTPUTS / job
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "annotated.jpg"
        cv2.imwrite(str(out_path), annotated)

        picked = pick_person(r, None, frame_w=width, frame_h=height)
        if picked is None:
            return JSONResponse({
                "image_url": f"/outputs/{job}/annotated.jpg",
                "analysis": {"error": "No person detected in this frame"},
            })
        k, _, _ = picked
        parsed_fl = _parse_floor_line(floor_line)
        analysis_dict = analyze_single_frame(k, floor_line=parsed_fl)

        return JSONResponse({
            "image_url": f"/outputs/{job}/annotated.jpg",
            "frame_time": t_sec,
            "fps": fps,
            "width": width,
            "height": height,
            "analysis": analysis_dict,
        })
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
    finally:
        _cleanup(in_path)


@app.post("/predict_frame_youtube")
async def predict_frame_youtube(
    url: str = Form(...),
    t_sec: float = Form(default=0.0),
    floor_line: Optional[str] = Form(default=None),
):
    """Same as /predict_frame but for a YouTube URL — extract one frame at
    t_sec, annotate it, analyze."""
    if not _is_youtube(url):
        return JSONResponse({"error": "Only youtube.com / youtu.be URLs are accepted."}, status_code=400)
    job = uuid.uuid4().hex
    out_template = UPLOADS / f"{job}.mp4"
    try:
        opts = {**YDL_OPTS, "outtmpl": str(out_template)}
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        resolved = Path(ydl.prepare_filename(info))
        video_path = resolved if resolved.exists() else out_template
        if not video_path.exists():
            return JSONResponse({"error": "YouTube download failed"}, status_code=500)

        r = _read_frame_at(video_path, t_sec)
        if r is None:
            return JSONResponse({"error": f"Could not read frame at t={t_sec}s"}, status_code=500)
        frame, fps, width, height = r

        results = model.predict(source=frame, conf=CONF, verbose=False, stream=True)
        rr = next(results)
        annotated = rr.plot()

        out_dir = OUTPUTS / job
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "annotated.jpg"
        cv2.imwrite(str(out_path), annotated)

        picked = pick_person(rr, None, frame_w=width, frame_h=height)
        if picked is None:
            return JSONResponse({
                "image_url": f"/outputs/{job}/annotated.jpg",
                "analysis": {"error": "No person detected in this frame"},
            })
        k, _, _ = picked
        parsed_fl = _parse_floor_line(floor_line)
        analysis_dict = analyze_single_frame(k, floor_line=parsed_fl)

        return JSONResponse({
            "image_url": f"/outputs/{job}/annotated.jpg",
            "frame_time": t_sec,
            "fps": fps,
            "width": width,
            "height": height,
            "analysis": analysis_dict,
        })
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
    finally:
        for p in UPLOADS.glob(f"{job}.*"):
            _cleanup(p)