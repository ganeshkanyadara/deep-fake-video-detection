#!/usr/bin/env python3
"""
FakeSTormer Web Application — FastAPI Backend
==============================================
Serves a deepfake video detection web interface powered by the FakeSTormer model.

Usage:
    python app.py
    # → Open http://localhost:8000
"""

import os
import sys
import uuid
import json
import time
import shutil
import asyncio
import threading
from datetime import datetime, timedelta
from pathlib import Path

import torch
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form
from fastapi.responses import (
    HTMLResponse, JSONResponse, FileResponse, StreamingResponse
)
from fastapi.staticfiles import StaticFiles

# ─── Project paths ───────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()
UPLOAD_DIR = PROJECT_ROOT / "uploads"
RESULTS_DIR = PROJECT_ROOT / "results"
STATIC_DIR = PROJECT_ROOT / "static"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ─── Import inference pipeline ───────────────────────────────────
sys.path.insert(0, str(PROJECT_ROOT))
from inference import (
    build_and_load,
    extract_frames,
    crop_faces,
    preprocess_frames,
    save_heatmap_images,
    _single_forward,
)
from fakest_frame_finder import (
    extract_all_frames,
    scan_all_clips,
    run_explainability_on_clip,
    generate_fakest_frame_report,
)
from temporal_inference import (
    extract_frames_at_fps,
    generate_sliding_window_clips,
    run_clip_inference,
    aggregate_frame_scores,
    smooth_scores,
    detect_peaks,
    build_segments,
    select_representative_frames,
    compute_segment_explainability,
    compute_video_score,
    generate_temporal_report,
    TemporalInferenceResult,
)
from explainability import AttentionStore, compute_grad_attention

# ─── Settings ────────────────────────────────────────────────────
MAX_UPLOAD_SIZE = 100 * 1024 * 1024  # 100 MB
DEFAULT_MODEL = "c23"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOTAL_FRAMES = 12
CLIP_FRAMES = 4
THRESHOLD = 0.45
JOB_TTL_MINUTES = 30  # auto-cleanup after 30 min

# ─── Optimize CPU inference ─────────────────────────────────────
num_cpu = os.cpu_count() or 4
torch.set_num_threads(min(num_cpu, 8))
torch.set_grad_enabled(False)

# ─── Global state ───────────────────────────────────────────────
MODEL = None
JOBS: dict = {}  # job_id → { status, progress, result, created_at, ... }


# ═══════════════════════════════════════════════════════════════
#  FastAPI App
# ═══════════════════════════════════════════════════════════════

app = FastAPI(title="FakeSTormer — Deepfake Video Detector")

# Serve static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ─── Startup: load model ────────────────────────────────────────
@app.on_event("startup")
async def startup_load_model():
    global MODEL
    print(f"\n{'='*60}")
    print(f"  FakeSTormer Web App — Starting Up")
    print(f"  Device: {DEVICE} (threads={torch.get_num_threads()})")
    print(f"  Model:  {DEFAULT_MODEL.upper()}")
    print(f"{'='*60}\n")
    MODEL = build_and_load(DEFAULT_MODEL, DEVICE)
    print(f"\n[READY] Server is ready at http://localhost:8000\n")


# ─── Serve frontend ─────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(404, "Frontend not found")
    return HTMLResponse(index_path.read_text())


# ─── Upload + Analyze ───────────────────────────────────────────
@app.post("/api/analyze")
async def analyze_video(
    video: UploadFile = File(...),
    skip_face_crop: bool = Form(False),
):
    """Upload a video and start deepfake analysis."""
    # Validate file type
    filename = video.filename or "video.mp4"
    ext = Path(filename).suffix.lower()
    allowed = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {', '.join(allowed)}")

    # Read and validate size
    content = await video.read()
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            400,
            f"File too large ({len(content) / 1024 / 1024:.1f}MB). Max: {MAX_UPLOAD_SIZE / 1024 / 1024:.0f}MB"
        )

    # Create job
    job_id = str(uuid.uuid4())[:12]
    job_dir = RESULTS_DIR / job_id
    job_dir.mkdir(exist_ok=True)

    # Save uploaded video
    video_path = UPLOAD_DIR / f"{job_id}{ext}"
    with open(video_path, "wb") as f:
        f.write(content)

    # Initialize job state
    JOBS[job_id] = {
        "status": "queued",
        "progress": 0,
        "stage": "queued",
        "message": "Video uploaded, starting analysis...",
        "result": None,
        "error": None,
        "created_at": datetime.now(),
        "video_path": str(video_path),
        "skip_face_crop": skip_face_crop,
        "filename": filename,
    }

    # Run analysis in background thread
    thread = threading.Thread(
        target=_run_analysis,
        args=(job_id, str(video_path), str(job_dir), skip_face_crop),
        daemon=True,
    )
    thread.start()

    return JSONResponse({"job_id": job_id, "status": "queued"})


def _update_job(job_id: str, stage: str, progress: int, message: str):
    """Update job progress."""
    if job_id in JOBS:
        JOBS[job_id]["stage"] = stage
        JOBS[job_id]["progress"] = progress
        JOBS[job_id]["message"] = message
        JOBS[job_id]["status"] = "processing"


def _run_analysis(job_id: str, video_path: str, output_dir: str, skip_face_crop: bool):
    """Run the full inference pipeline (called in background thread)."""
    global MODEL
    try:
        # Stage 1: Extract frames
        _update_job(job_id, "extracting_frames", 10, "Extracting frames from video...")
        raw_frames = extract_frames(video_path, TOTAL_FRAMES)

        # Stage 2: Face detection + cropping
        if skip_face_crop:
            _update_job(job_id, "preprocessing", 30, "Preprocessing frames (no face crop)...")
            frames_used = raw_frames
            # Single forward pass
            _update_job(job_id, "analyzing", 40, "Running deepfake analysis (CPU)... This may take a minute.")
            inp = preprocess_frames(raw_frames, crop_margin=15).to(DEVICE)
            t0 = time.time()
            outputs = MODEL(inp)
            elapsed = time.time() - t0
            out = outputs[0] if isinstance(outputs, list) else outputs
            cls_prob = float(torch.sigmoid(out["cls"]).detach().cpu().numpy()[0, 0])
            temporal_hm = torch.sigmoid(out["hm"]).detach().cpu().numpy()
            spatial_probs = out["temp_loc"].sigmoid().detach().cpu().numpy()
            
            # Normalize spatial probs in memory
            if np.max(spatial_probs) > 0:
                spatial_probs = (spatial_probs / np.max(spatial_probs)) * cls_prob

            decision_score = cls_prob
        else:
            _update_job(job_id, "detecting_faces", 20, "Detecting faces and running multi-clip analysis...")

            SCALES = [
                (1.3, 15),
                (1.5, 0),
            ]

            best_decision = -1.0
            best_cls = -1.0
            best_hm = None
            best_sp = None
            best_frames = None
            t0 = time.time()
            
            num_clips = TOTAL_FRAMES // CLIP_FRAMES
            total_steps = num_clips * len(SCALES)
            step = 0

            for clip_idx in range(num_clips):
                start_idx = clip_idx * CLIP_FRAMES
                clip_frames = raw_frames[start_idx : start_idx + CLIP_FRAMES]
                
                for enlarge, margin in SCALES:
                    step += 1
                    progress = 30 + int((step / total_steps) * 40)
                    _update_job(
                        job_id, "analyzing",
                        progress,
                        f"Analyzing clip {clip_idx+1}/{num_clips} at scale {enlarge}..."
                    )

                    face_frames = crop_faces(clip_frames, enlarge=enlarge, device=DEVICE)
                    if len(face_frames) != CLIP_FRAMES: continue
                    sp, cls, hm = _single_forward(MODEL, face_frames, DEVICE, crop_margin=margin)
                    
                    cls_s = float(cls[0, 0])
                    sp_s = float(np.max(sp))
                    hm_s = float(np.max(hm))

                    decision = cls_s

                    if decision > best_decision:
                        best_cls = cls_s
                        best_decision = decision
                        best_hm = hm
                        best_sp = sp
                        best_frames = face_frames

            if best_decision < 0:
                best_decision = 0.0
                best_cls = 0.0
                best_frames = raw_frames[:CLIP_FRAMES]
                best_sp = np.zeros((1, CLIP_FRAMES))
                best_hm = np.zeros((1, 1, CLIP_FRAMES, 14, 14))

            # Normalize spatial probs to match cls confidence for UI representation
            if np.max(best_sp) > 0:
                best_sp = (best_sp / np.max(best_sp)) * best_cls

            elapsed = time.time() - t0
            cls_prob = best_cls
            temporal_hm = best_hm
            spatial_probs = best_sp
            decision_score = best_decision
            frames_used = best_frames

        # Stage 3: Determine verdict
        label = "FAKE" if decision_score > THRESHOLD else "REAL"

        # Stage 4: Generate heatmap visualizations
        _update_job(job_id, "generating_heatmaps", 80, "Generating heatmap visualizations...")

        results = {
            "label": label,
            "decision_score": decision_score,
            "cls_prob": cls_prob,
            "temporal_hm": temporal_hm,
            "spatial_probs": spatial_probs,
            "frames": frames_used,
            "inference_time": elapsed,
        }

        save_heatmap_images(results, output_dir=output_dir)

        # Stage 5: Save result JSON
        result_json = {
            "label": label,
            "decision_score": round(decision_score, 6),
            "cls_prob": round(cls_prob, 6),
            "inference_time": round(elapsed, 3),
            "threshold": THRESHOLD,
            "model": DEFAULT_MODEL.upper(),
            "device": DEVICE,
            "num_frames": CLIP_FRAMES,
            "spatial_probs": [round(float(x), 6) for x in spatial_probs[0]],
            "heatmap_stats": {
                "min": round(float(temporal_hm.min()), 6),
                "max": round(float(temporal_hm.max()), 6),
                "mean": round(float(temporal_hm.mean()), 6),
            },
            "frames": [],
        }

        # List generated frame files
        for i in range(CLIP_FRAMES):
            frame_info = {
                "index": i,
                "spatial_prob": round(float(spatial_probs[0, i]), 6),
                "original": f"frame_{i}_original.png",
                "heatmap": f"frame_{i}_heatmap.png",
                "overlay": f"frame_{i}_overlay.png",
            }
            result_json["frames"].append(frame_info)

        result_json["summary_image"] = "summary.png"

        # Save JSON
        with open(os.path.join(output_dir, "result.json"), "w") as f:
            json.dump(result_json, f, indent=2)

        # Update job as complete
        JOBS[job_id]["status"] = "complete"
        JOBS[job_id]["progress"] = 100
        JOBS[job_id]["stage"] = "complete"
        JOBS[job_id]["message"] = f"Analysis complete: {label}"
        JOBS[job_id]["result"] = result_json

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[ERROR] Job {job_id} failed:\n{tb}")
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["stage"] = "error"
        JOBS[job_id]["message"] = str(e)
        JOBS[job_id]["error"] = str(e)

    finally:
        # Clean up uploaded video
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
        except Exception:
            pass


# ─── SSE Progress Stream ────────────────────────────────────────
@app.get("/api/status/{job_id}")
async def job_status_sse(job_id: str, request: Request):
    """Server-Sent Events stream for real-time progress updates."""
    if job_id not in JOBS:
        raise HTTPException(404, f"Job not found: {job_id}")

    async def event_generator():
        while True:
            if await request.is_disconnected():
                break

            job = JOBS.get(job_id)
            if not job:
                break

            data = json.dumps({
                "status": job["status"],
                "stage": job["stage"],
                "progress": job["progress"],
                "message": job["message"],
            })
            yield f"data: {data}\n\n"

            if job["status"] in ("complete", "error"):
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ─── Get Results ─────────────────────────────────────────────────
@app.get("/api/results/{job_id}")
async def get_results(job_id: str):
    """Get completed analysis results."""
    if job_id not in JOBS:
        raise HTTPException(404, f"Job not found: {job_id}")

    job = JOBS[job_id]
    if job["status"] == "error":
        raise HTTPException(500, f"Analysis failed: {job['error']}")
    if job["status"] != "complete":
        return JSONResponse({"status": job["status"], "progress": job["progress"]})

    return JSONResponse(job["result"])


# ─── Serve result images ────────────────────────────────────────
@app.get("/api/results/{job_id}/frames/{filename}")
async def get_result_frame(job_id: str, filename: str):
    """Serve individual frame/heatmap images."""
    file_path = RESULTS_DIR / job_id / filename
    if not file_path.exists():
        raise HTTPException(404, f"File not found: {filename}")
    return FileResponse(str(file_path), media_type="image/png")


# ─── Cleanup old jobs ───────────────────────────────────────────
@app.on_event("startup")
async def start_cleanup_task():
    async def cleanup_loop():
        while True:
            await asyncio.sleep(300)  # check every 5 min
            cutoff = datetime.now() - timedelta(minutes=JOB_TTL_MINUTES)
            expired = [
                jid for jid, j in JOBS.items()
                if j["created_at"] < cutoff
            ]
            for jid in expired:
                job_dir = RESULTS_DIR / jid
                if job_dir.exists():
                    shutil.rmtree(job_dir, ignore_errors=True)
                JOBS.pop(jid, None)
            if expired:
                print(f"[CLEANUP] Removed {len(expired)} expired jobs.")

    asyncio.ensure_future(cleanup_loop())


# ─── Health endpoint ─────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "device": DEVICE,
        "model": DEFAULT_MODEL.upper(),
        "active_jobs": len(JOBS),
    }


# ═══════════════════════════════════════════════════════════════
#  Fakest Frame Finder — Full Video Scan
# ═══════════════════════════════════════════════════════════════

@app.post("/api/analyze-fakest")
async def analyze_fakest_frame(
    video: UploadFile = File(...),
    fps: float = Form(30.0),
):
    """Upload a video and find the fakest frame with explainability."""
    filename = video.filename or "video.mp4"
    ext = Path(filename).suffix.lower()
    allowed = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    content = await video.read()
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(400, f"File too large ({len(content)/1024/1024:.1f}MB). Max: {MAX_UPLOAD_SIZE/1024/1024:.0f}MB")

    job_id = str(uuid.uuid4())[:12]
    job_dir = RESULTS_DIR / job_id
    job_dir.mkdir(exist_ok=True)

    video_path = UPLOAD_DIR / f"{job_id}{ext}"
    with open(video_path, "wb") as f:
        f.write(content)

    JOBS[job_id] = {
        "status": "queued",
        "progress": 0,
        "stage": "queued",
        "message": "Video uploaded, starting fakest frame scan...",
        "result": None,
        "error": None,
        "created_at": datetime.now(),
        "video_path": str(video_path),
        "filename": filename,
        "job_type": "fakest_frame",
    }

    thread = threading.Thread(
        target=_run_fakest_frame_analysis,
        args=(job_id, str(video_path), str(job_dir), fps),
        daemon=True,
    )
    thread.start()

    return JSONResponse({"job_id": job_id, "status": "queued"})


def _run_fakest_frame_analysis(job_id: str, video_path: str, output_dir: str, target_fps: float):
    """Run the fakest frame finder pipeline in a background thread."""
    global MODEL
    try:
        import cv2 as _cv2
        import matplotlib
        matplotlib.use('Agg')

        # Step 1: Extract frames
        _update_job(job_id, "extracting_frames", 5, f"Extracting frames at {target_fps} fps...")
        frames, frame_indices, video_fps, total_frame_count = extract_all_frames(
            video_path, target_fps=target_fps
        )
        n = len(frames)
        if n < 4:
            while len(frames) < 4:
                frames.append(frames[-1])
                frame_indices.append(frame_indices[-1])
            n = len(frames)

        duration = total_frame_count / video_fps if video_fps > 0 else 0

        # Step 2: Build model & scan all clips
        num_clips = max(1, n - 3)
        _update_job(job_id, "detecting_faces", 15, f"Scanning {num_clips} clips across {n} frames...")
        if MODEL is None:
            MODEL = build_and_load(DEFAULT_MODEL, DEVICE)

        def _progress_cb(clip_idx, total, msg):
            pct = 15 + int((clip_idx / max(1, total)) * 30)  # 15% → 45%
            _update_job(job_id, "detecting_faces", pct, msg)

        t0 = time.time()
        per_frame_scores, clip_results = scan_all_clips(
            MODEL, frames, DEVICE, progress_callback=_progress_cb
        )
        scan_time = time.time() - t0

        if len(clip_results) == 0:
            raise RuntimeError("No faces detected in any frame. Cannot analyze the video.")

        # Step 3: Find the fakest frame
        _update_job(job_id, "analyzing", 50, "Identifying fakest frame...")

        # Cap helper — prevents display of a flat 100%
        def _cap(v, mx=0.999):
            return min(float(v), mx)

        fakest_idx = int(np.argmax(per_frame_scores))
        fakest_score = _cap(per_frame_scores[fakest_idx])
        fakest_ts = frame_indices[fakest_idx] / video_fps if video_fps > 0 else 0

        # Find the clip that contains the fakest frame
        best_clip = None
        best_clip_score = -1
        for cr in clip_results:
            if cr['start'] <= fakest_idx < cr['start'] + 4:
                if cr['cls_score'] > best_clip_score:
                    best_clip_score = cr['cls_score']
                    best_clip = cr
        if best_clip is None:
            best_clip = max(clip_results, key=lambda x: x['cls_score'])

        # Step 4: Run explainability on the fakest clip
        _update_job(job_id, "generating_heatmaps", 65, "Running Gradient × Attention explainability...")
        attribution, cls_prob = run_explainability_on_clip(
            MODEL, best_clip['face_frames'], DEVICE
        )

        pred_label = "FAKE" if cls_prob > THRESHOLD else "REAL"

        # Step 5: Generate visualizations
        _update_job(job_id, "generating_heatmaps", 80, "Generating publication-quality visualizations...")
        report_path, standalone_path = generate_fakest_frame_report(
            video_path, frames, frame_indices, video_fps,
            per_frame_scores, clip_results,
            fakest_idx, best_clip,
            attribution, cls_prob,
            out_dir=output_dir,
        )

        # Also save individual fakest frame images for the API
        clip_start = best_clip['start']
        frame_in_clip = max(0, min(3, fakest_idx - clip_start))
        fakest_face = np.array(best_clip['face_frames'][frame_in_clip])
        fakest_attr = attribution[frame_in_clip]

        # Save original fakest frame
        from PIL import Image as _PILImage
        _PILImage.fromarray(fakest_face).save(os.path.join(output_dir, 'fakest_original.png'))

        # Save overlay
        import matplotlib.cm as _cm
        def _n(m):
            lo, hi = m.min(), m.max()
            return (m - lo) / (hi - lo + 1e-8)
        h, w = fakest_face.shape[:2]
        a = np.clip(_cv2.resize(_n(fakest_attr), (w, h), interpolation=_cv2.INTER_CUBIC), 0, 1)
        hm = (_cm.jet(a)[:, :, :3] * 255).astype(np.uint8)
        overlay = _cv2.addWeighted(fakest_face, 0.45, hm, 0.55, 0)
        _PILImage.fromarray(overlay).save(os.path.join(output_dir, 'fakest_overlay.png'))
        _PILImage.fromarray(hm).save(os.path.join(output_dir, 'fakest_heatmap.png'))

        # Save all 4 clip frames with overlays
        for i in range(4):
            fi = np.array(best_clip['face_frames'][i])
            ai = attribution[i]
            _PILImage.fromarray(fi).save(os.path.join(output_dir, f'clip_frame_{i}_original.png'))
            h2, w2 = fi.shape[:2]
            a2 = np.clip(_cv2.resize(_n(ai), (w2, h2), interpolation=_cv2.INTER_CUBIC), 0, 1)
            hm2 = (_cm.jet(a2)[:, :, :3] * 255).astype(np.uint8)
            ov2 = _cv2.addWeighted(fi, 0.45, hm2, 0.55, 0)
            _PILImage.fromarray(ov2).save(os.path.join(output_dir, f'clip_frame_{i}_overlay.png'))

        # Build per-frame timeline data
        timestamps = [fi / video_fps for fi in frame_indices] if video_fps > 0 else list(range(n))
        timeline_data = []
        for i in range(n):
            timeline_data.append({
                "index": i,
                "timestamp": round(timestamps[i], 2),
                "fake_score": round(_cap(per_frame_scores[i]), 4),
                "is_fakest": (i == fakest_idx),
            })

        # Top-5 fakest frames
        top5_indices = np.argsort(per_frame_scores)[::-1][:5].tolist()
        top5_data = []
        for idx in top5_indices:
            top5_data.append({
                "index": idx,
                "timestamp": round(timestamps[idx], 2),
                "fake_score": round(_cap(per_frame_scores[idx]), 4),
            })

        # Clip frame info
        clip_frames_data = []
        for i in range(4):
            gidx = clip_start + i
            clip_frames_data.append({
                "clip_index": i,
                "global_index": gidx,
                "timestamp": round(timestamps[gidx], 2) if gidx < len(timestamps) else 0,
                "sp_score": round(_cap(best_clip['sp_scores'][i]), 4),
                "is_fakest": (gidx == fakest_idx),
                "original": f"clip_frame_{i}_original.png",
                "overlay": f"clip_frame_{i}_overlay.png",
            })

        result_json = {
            "label": pred_label,
            "cls_prob": round(_cap(cls_prob), 4),
            "fakest_frame": {
                "index": fakest_idx,
                "timestamp": round(fakest_ts, 2),
                "fake_score": round(_cap(fakest_score), 4),
                "original": "fakest_original.png",
                "overlay": "fakest_overlay.png",
                "heatmap": "fakest_heatmap.png",
            },
            "video_info": {
                "fps": round(video_fps, 1),
                "total_frames": total_frame_count,
                "duration": round(duration, 1),
                "sampled_frames": n,
                "clips_scanned": len(clip_results),
            },
            "timeline": timeline_data,
            "top5": top5_data,
            "clip_frames": clip_frames_data,
            "scan_time": round(scan_time, 2),
            "model": DEFAULT_MODEL.upper(),
            "device": DEVICE,
            "threshold": THRESHOLD,
            "report_image": "fakest_frame_report.png",
            "standalone_image": "fakest_frame_standalone.png",
        }

        JOBS[job_id]["status"] = "complete"
        JOBS[job_id]["progress"] = 100
        JOBS[job_id]["stage"] = "complete"
        JOBS[job_id]["message"] = f"Fakest frame found: {pred_label} at t={fakest_ts:.1f}s"
        JOBS[job_id]["result"] = result_json

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[ERROR] Fakest Frame Job {job_id} failed:\n{tb}")
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["stage"] = "error"
        JOBS[job_id]["message"] = str(e)
        JOBS[job_id]["error"] = str(e)

    finally:
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════
#  Temporal Inference — Full Pipeline Analysis
# ═══════════════════════════════════════════════════════════════

@app.post("/api/analyze-temporal")
async def analyze_temporal(
    video: UploadFile = File(...),
    fps: float = Form(10.0),
    top_k: int = Form(3),
):
    """Upload a video and run the full temporal inference pipeline."""
    filename = video.filename or "video.mp4"
    ext = Path(filename).suffix.lower()
    allowed = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    top_k = max(1, min(int(top_k), 5))    # clamp to 1–5
    fps = max(5.0, min(float(fps), 24.0))  # clamp to 5–24

    content = await video.read()
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(400, f"File too large ({len(content)/1024/1024:.1f}MB). Max: {MAX_UPLOAD_SIZE/1024/1024:.0f}MB")

    job_id = str(uuid.uuid4())[:12]
    job_dir = RESULTS_DIR / job_id
    job_dir.mkdir(exist_ok=True)

    video_path = UPLOAD_DIR / f"{job_id}{ext}"
    with open(video_path, "wb") as f:
        f.write(content)

    JOBS[job_id] = {
        "status": "queued",
        "progress": 0,
        "stage": "queued",
        "message": "Video uploaded, starting temporal analysis...",
        "result": None,
        "error": None,
        "created_at": datetime.now(),
        "video_path": str(video_path),
        "filename": filename,
        "job_type": "temporal",
    }

    thread = threading.Thread(
        target=_run_temporal_analysis,
        args=(job_id, str(video_path), str(job_dir), fps, top_k),
        daemon=True,
    )
    thread.start()

    return JSONResponse({"job_id": job_id, "status": "queued"})


def _run_temporal_analysis(job_id: str, video_path: str, output_dir: str,
                           target_fps: float, top_k: int):
    """Run the full temporal inference pipeline in a background thread."""
    global MODEL
    try:
        import matplotlib
        matplotlib.use('Agg')
        import cv2 as _cv2
        import matplotlib.cm as _cm
        from PIL import Image as _PILImage

        # Step 1: Extract frames
        _update_job(job_id, "extracting_frames", 5,
                    f"Extracting frames at {target_fps} fps...")
        frames, frame_indices, video_fps, total_frame_count = \
            extract_frames_at_fps(video_path, target_fps=target_fps)

        n = len(frames)
        if n < 4:
            while len(frames) < 4:
                frames.append(frames[-1])
                frame_indices.append(frame_indices[-1])
            n = len(frames)

        duration = total_frame_count / video_fps if video_fps > 0 else 0

        # Step 2: Generate clips
        clip_indices = generate_sliding_window_clips(n, clip_size=4, stride=1)
        _update_job(job_id, "detecting_faces", 10,
                    f"Scanning {len(clip_indices)} overlapping clips...")

        # Step 3: Model inference
        if MODEL is None:
            MODEL = build_and_load(DEFAULT_MODEL, DEVICE)

        def _progress_cb(ci, total, msg):
            pct = 10 + int((ci / max(1, total)) * 40)
            _update_job(job_id, "analyzing", pct, msg)

        t0 = time.time()
        clip_results = run_clip_inference(
            MODEL, frames, clip_indices, DEVICE,
            progress_callback=_progress_cb,
        )
        scan_time = time.time() - t0

        if not clip_results:
            raise RuntimeError("No faces detected in any clip.")

        # Step 4: Aggregate scores
        _update_job(job_id, "analyzing", 55, "Aggregating frame scores...")
        raw_scores = aggregate_frame_scores(clip_results, n)

        # Step 5: Smooth
        smoothed = smooth_scores(raw_scores, sigma=2.0)

        # Step 6: Peak detection
        _update_job(job_id, "analyzing", 60, "Detecting peaks...")
        timestamps = np.array([fi / video_fps for fi in frame_indices[:n]])
        peaks, peak_props = detect_peaks(smoothed)

        # Step 7: Segments
        segments = build_segments(smoothed, peaks, top_k=top_k)

        # Step 8: Representative frames
        representative_frames = select_representative_frames(segments, smoothed)

        # Step 9: Explainability
        _update_job(job_id, "generating_heatmaps", 65,
                    f"Running explainability on {len(representative_frames)} segments...")
        explainability_results = compute_segment_explainability(
            MODEL, clip_results, representative_frames, DEVICE,
        )

        # Step 10: Video-level score
        video_score = compute_video_score(clip_results, top_k=top_k)
        video_label = "FAKE" if video_score > THRESHOLD else "REAL"
        total_time = time.time() - t0

        # Build TemporalInferenceResult for visualization
        result_obj = TemporalInferenceResult(
            video_score=video_score,
            video_label=video_label,
            video_fps=video_fps,
            duration=duration,
            raw_scores=raw_scores,
            smoothed_scores=smoothed,
            frame_indices=frame_indices[:n],
            timestamps=timestamps,
            segments=segments,
            peaks=peaks,
            representative_frames=representative_frames,
            explainability=explainability_results,
            clip_results=clip_results,
            num_frames_sampled=n,
            num_clips_scanned=len(clip_results),
            scan_time=scan_time,
            total_time=total_time,
        )

        # Generate visualizations
        _update_job(job_id, "generating_heatmaps", 80,
                    "Generating temporal analysis report...")
        generate_temporal_report(result_obj, video_path, out_dir=output_dir)

        # Cap helper — prevents display of a flat 100%
        def _cap(v, mx=0.999):
            return min(float(v), mx)

        # Save individual segment images for the API
        def _n(m):
            lo, hi = m.min(), m.max()
            return (m - lo) / (hi - lo + 1e-8)

        # Trim video to each segment's time range with ffmpeg
        import subprocess, shutil
        _vext = os.path.splitext(video_path)[1]
        for _si, _seg in enumerate(segments):
            _st_raw = float(timestamps[_seg.start])
            _et_raw = float(timestamps[_seg.end])
            
            # Add 2 seconds of padding on both sides for better video context
            _st = max(0.0, _st_raw - 2.0)
            _et = min(duration, _et_raw + 2.0)
            _dur = max(_et - _st, 0.5)
            
            _svid = os.path.join(output_dir, f"segment_{_si}_video{_vext}")
            if not os.path.exists(_svid):
                try:
                    subprocess.run([
                        "ffmpeg", "-y",
                        "-i", video_path,
                        "-ss", str(_st), "-t", str(_dur),
                        "-c:v", "libx264", "-c:a", "aac",
                        "-pix_fmt", "yuv420p", "-async", "1",
                        "-avoid_negative_ts", "make_zero", _svid
                    ], capture_output=True, timeout=60)
                except Exception as e:
                    print(f"[WARN] ffmpeg trim failed: {e}")
                    shutil.copy2(video_path, _svid)

        segments_json = []
        for ri, expl in enumerate(explainability_results):
            seg = segments[ri]
            seg_idx, fidx, sc = representative_frames[ri]

            _PILImage.fromarray(expl.face_image).save(
                os.path.join(output_dir, f'segment_{ri}_original.png'))

            h, w = expl.face_image.shape[:2]
            a = np.clip(_cv2.resize(_n(expl.frame_attribution), (w, h),
                                     interpolation=_cv2.INTER_CUBIC), 0, 1)
            hm_img = (_cm.jet(a)[:, :, :3] * 255).astype(np.uint8)
            overlay = _cv2.addWeighted(expl.face_image, 0.45, hm_img, 0.55, 0)
            _PILImage.fromarray(overlay).save(
                os.path.join(output_dir, f'segment_{ri}_overlay.png'))
            _PILImage.fromarray(hm_img).save(
                os.path.join(output_dir, f'segment_{ri}_heatmap.png'))

            # Gather clip cls_scores that overlap this segment + save frames
            seg_clip_scores = []
            for cr in clip_results:
                clip_end = cr.start_idx + 3
                if cr.start_idx <= seg.end and clip_end >= seg.start:
                    seg_clip_scores.append({
                        "clip_start": int(cr.start_idx),
                        "cls_score": round(_cap(cr.cls_score), 4),
                        "_cr": cr,  # temp ref for frame saving
                    })
            # Sort by score descending, keep top 5 for display
            seg_clip_scores.sort(key=lambda x: x["cls_score"], reverse=True)
            seg_clip_scores = seg_clip_scores[:5]

            # Save Gradient×Attention overlays for top clips
            for ci, cdata in enumerate(seg_clip_scores):
                cr = cdata.pop("_cr")
                frame_files = []
                try:
                    # Run Gradient×Attention on this clip's face frames
                    inp_clip = preprocess_frames(cr.face_frames, crop_margin=15).to(DEVICE)
                    B_c, C_c, T_c, H_c, W_c = inp_clip.shape
                    pH, pW = H_c // 16, W_c // 16

                    store = AttentionStore(MODEL)
                    store.hook()
                    inp_g = inp_clip.clone().detach().requires_grad_(True)
                    MODEL.zero_grad()
                    with torch.enable_grad():
                        outs = MODEL(inp_g)
                        out = outs[0] if isinstance(outs, list) else outs
                        out['cls'].squeeze().backward(retain_graph=False)
                    grad_att = compute_grad_attention(store, B_c, T_c, pH, pW)
                    grad_att_np = grad_att[0].cpu().numpy()  # (4, pH, pW)
                    store.restore()
                    store.clear()

                    for fi in range(4):
                        face_np = np.array(cr.face_frames[fi])
                        fh, fw = face_np.shape[:2]
                        overlay_name = f'seg{ri}_clip{ci}_f{fi}_overlay.png'
                        attr = grad_att_np[fi]  # (pH, pW)
                        attr_up = np.clip(_cv2.resize(
                            _n(attr), (fw, fh),
                            interpolation=_cv2.INTER_CUBIC), 0, 1)
                        hm_color = (_cm.jet(attr_up)[:, :, :3] * 255).astype(np.uint8)
                        ov = _cv2.addWeighted(face_np, 0.45, hm_color, 0.55, 0)
                        _PILImage.fromarray(ov).save(
                            os.path.join(output_dir, overlay_name))
                        frame_files.append({
                            "overlay": overlay_name,
                            "sp_score": round(_cap(cr.sp_scores[fi]), 4),
                        })
                except Exception as e:
                    print(f"[WARN] Grad×Att failed for clip {ci}: {e}")
                    # Fallback: save plain face frames
                    for fi in range(4):
                        face_np = np.array(cr.face_frames[fi])
                        overlay_name = f'seg{ri}_clip{ci}_f{fi}_overlay.png'
                        _PILImage.fromarray(face_np).save(
                            os.path.join(output_dir, overlay_name))
                        frame_files.append({
                            "overlay": overlay_name,
                            "sp_score": round(_cap(cr.sp_scores[fi]), 4),
                        })
                cdata["frames"] = frame_files

            segments_json.append({
                "index": ri,
                "start_frame": int(seg.start),
                "end_frame": int(seg.end),
                "start_time": round(float(timestamps[seg.start]), 2),
                "end_time": round(float(timestamps[seg.end]), 2),
                "peak_frame": int(seg.peak_idx),
                "peak_score": round(_cap(seg.peak_score), 4),
                "representative_frame": int(fidx),
                "representative_score": round(_cap(sc), 4),
                "cls_prob": round(_cap(expl.cls_prob), 4),
                "clip_scores": seg_clip_scores,
                "video_clip": f"segment_{ri}_video{_vext}",
                "original": f"segment_{ri}_original.png",
                "overlay": f"segment_{ri}_overlay.png",
                "heatmap": f"segment_{ri}_heatmap.png",
            })



        # Timeline data (subsample if too many frames)
        step = max(1, n // 500)
        timeline_data = []
        for i in range(0, n, step):
            timeline_data.append({
                "index": int(i),
                "timestamp": round(float(timestamps[i]), 2),
                "raw_score": round(float(raw_scores[i]), 6),
                "smoothed_score": round(float(smoothed[i]), 6),
            })

        result_json = {
            "label": video_label,
            "video_score": round(_cap(video_score), 4),
            "video_info": {
                "fps": round(float(video_fps), 1),
                "total_frames": int(total_frame_count),
                "duration": round(float(duration), 1),
                "sampled_frames": int(n),
                "clips_scanned": int(len(clip_results)),
            },
            "segments": segments_json,
            "peaks": [int(p) for p in peaks],
            "timeline": timeline_data,
            "scan_time": round(float(scan_time), 2),
            "total_time": round(float(total_time), 2),
            "model": DEFAULT_MODEL.upper(),
            "device": DEVICE,
            "threshold": float(THRESHOLD),
            "report_image": "temporal_analysis_report.png",
        }

        with open(os.path.join(output_dir, "result.json"), "w") as f:
            json.dump(result_json, f, indent=2)

        JOBS[job_id]["status"] = "complete"
        JOBS[job_id]["progress"] = 100
        JOBS[job_id]["stage"] = "complete"
        JOBS[job_id]["message"] = (
            f"Temporal analysis complete: {video_label} "
            f"({video_score*100:.1f}%), {len(segments)} segments"
        )
        JOBS[job_id]["result"] = result_json

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[ERROR] Temporal Job {job_id} failed:\n{tb}")
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["stage"] = "error"
        JOBS[job_id]["message"] = str(e)
        JOBS[job_id]["error"] = str(e)

    finally:
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════
#  Run
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 60)
    print("  Starting FakeSTormer Web Application...")
    print("  Open http://localhost:8000 in your browser")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
