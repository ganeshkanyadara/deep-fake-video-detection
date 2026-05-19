#!/usr/bin/env python3
"""
FakeSTormer — Fakest Frame Finder
===================================
Scans an entire video frame-by-frame using a sliding window of 4-frame clips,
identifies the frame with the HIGHEST fake probability, and produces a
publication-quality explainability visualization.

How it works:
  For a 5-second video at 30 fps → 150 total frames.
  By default we sample ALL 30 frames per second (target_fps=30).
  A sliding window of 4 frames sweeps across them → 147 overlapping clips.
  Each clip is run through FakeSTormer to get per-frame spatial probabilities.
  The frame with the highest averaged score is the "fakest frame".
  Gradient × Attention explainability is run on that clip.

The model works on 4-frame clips. This script:
  1. Extracts frames from the video at the target FPS rate
  2. Slides a 4-frame window across them, running inference on each clip
  3. Finds the per-frame fake score for every frame (averaged across overlapping clips)
  4. Identifies the #1 fakest frame
  5. Runs full Gradient × Attention explainability on the winning clip
  6. Generates a multi-panel figure with:
     - Timeline of fake probability across the entire video
     - The fakest frame with attribution heatmap overlay
     - Top-5 fakest frames gallery

Usage:
    python3 fakest_frame_finder.py --video path/to/video.mp4
    python3 fakest_frame_finder.py --video path/to/video.mp4 --fps 30 --device cpu
    python3 fakest_frame_finder.py --video path/to/video.mp4 --fps 1   # sample 1 frame/sec (faster)
"""

import os
import sys
import argparse
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe

from inference import build_and_load, crop_faces, preprocess_frames, _single_forward


# ═══════════════════════════════════════════════════════════════
#  Frame Extraction — Every Frame at target FPS
# ═══════════════════════════════════════════════════════════════

def extract_all_frames(video_path, target_fps=30):
    """
    Extract frames from video at a target FPS rate.

    Examples:
      - 5s video at target_fps=30 → ~150 frames (every frame at 30fps)
      - 5s video at target_fps=1  → ~5 frames   (1 per second)
      - 5s video at target_fps=5  → ~25 frames

    Returns: (list of PIL Images, frame_indices, video_fps, total_frame_count)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps if video_fps > 0 else 0

    # Calculate sampling interval
    # target_fps=30 at 30fps video → interval=1 (every frame)
    # target_fps=1  at 30fps video → interval=30 (1 per second)
    if target_fps >= video_fps:
        sample_interval = 1  # take every frame
    else:
        sample_interval = max(1, int(round(video_fps / target_fps)))

    print(f"  Video: {video_fps:.1f} fps, {total_frames} frames, {duration:.1f}s duration")
    print(f"  Sampling: 1 frame every {sample_interval} frames (≈{min(target_fps, video_fps):.0f} fps)")

    frames = []
    frame_indices = []
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_id % sample_interval == 0:
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(pil)
            frame_indices.append(frame_id)
        frame_id += 1

    cap.release()

    if not frames:
        raise RuntimeError(f"Could not read any frames from: {video_path}")

    print(f"  Extracted {len(frames)} frames")
    return frames, frame_indices, video_fps, total_frames


# ═══════════════════════════════════════════════════════════════
#  Sliding Window Scan
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def scan_all_clips(model, frames, device, enlarge=1.3, progress_callback=None):
    """
    Slide a 4-frame window across all extracted frames.
    For each clip, run inference and record per-frame spatial probabilities.

    Args:
        model: loaded FakeSTormer model
        frames: list of PIL Images (NOT modified by this function)
        device: 'cpu' or 'cuda'
        enlarge: face detection bounding box enlargement factor
        progress_callback: optional fn(clip_idx, total_clips, message) for UI updates

    Returns:
      - per_frame_scores: np.array of length len(frames) — aggregated fake score per frame
      - clip_results: list of dicts with clip-level details
    """
    # Work on a copy so we never mutate the caller's list
    working_frames = list(frames)
    n_original = len(working_frames)

    if n_original < 4:
        # Pad to 4 by repeating last frame
        while len(working_frames) < 4:
            working_frames.append(working_frames[-1])

    n = len(working_frames)
    per_frame_scores = np.zeros(n, dtype=np.float64)
    per_frame_counts = np.zeros(n, dtype=np.float64)
    clip_results = []

    num_clips = max(1, n - 3)  # sliding window of size 4

    for clip_idx in range(num_clips):
        clip_end = clip_idx + 4
        clip_frames_raw = working_frames[clip_idx:clip_end]

        # Pad if needed (should only happen if n < 4)
        while len(clip_frames_raw) < 4:
            clip_frames_raw.append(clip_frames_raw[-1])

        # Progress callback for UI
        if progress_callback and clip_idx % max(1, num_clips // 20) == 0:
            progress_callback(clip_idx, num_clips,
                            f"Scanning clip {clip_idx+1}/{num_clips}...")

        # Try face cropping with two scales
        face_frames = crop_faces(clip_frames_raw, enlarge=enlarge, device=device)
        if len(face_frames) != 4:
            face_frames = crop_faces(clip_frames_raw, enlarge=1.5, device=device)
        if len(face_frames) != 4:
            # Skip clips where face detection fails
            continue

        sp, cls, hm = _single_forward(model, face_frames, device, crop_margin=15)
        cls_s = float(cls[0, 0])
        sp_scores = sp[0]  # (4,) per-frame spatial probabilities

        # Record per-frame scores (each frame may appear in up to 4 clips)
        for i in range(4):
            fidx = clip_idx + i
            if fidx < n:
                per_frame_scores[fidx] += sp_scores[i]
                per_frame_counts[fidx] += 1

        clip_results.append({
            'start': clip_idx,
            'cls_score': cls_s,
            'sp_scores': sp_scores,
            'face_frames': face_frames,
        })

    # Average scores where a frame appears in multiple clips
    mask = per_frame_counts > 0
    per_frame_scores[mask] /= per_frame_counts[mask]

    # Trim back to original length (in case we padded)
    per_frame_scores = per_frame_scores[:n_original]

    return per_frame_scores, clip_results


# ═══════════════════════════════════════════════════════════════
#  Explainability on the Fakest Clip
# ═══════════════════════════════════════════════════════════════

def run_explainability_on_clip(model, face_frames, device, crop_margin=15):
    """
    Run Gradient × Attention explainability on a specific 4-frame clip.

    This uses the Chefer et al. (2021) technique: for each transformer layer,
    compute gradient × attention weight, keep positive contributions only,
    and propagate through the attention layers via matrix multiplication.

    Returns:
        attribution: numpy array (4, H, W) — per-frame spatial attribution maps
        cls_prob: float — sigmoid probability of the FAKE class
    """
    from explainability import AttentionStore, compute_grad_attention

    inp = preprocess_frames(face_frames, crop_margin=crop_margin).to(device)
    B, C, T, H, W = inp.shape
    pH, pW = H // 16, W // 16

    store = AttentionStore(model)
    store.hook()

    inp_g = inp.clone().detach().requires_grad_(True)
    model.zero_grad()
    with torch.enable_grad():
        outs = model(inp_g)
        out = outs[0] if isinstance(outs, list) else outs
        cls_p = torch.sigmoid(out['cls']).detach().cpu().item()
        score = out['cls'].squeeze()
        score.backward(retain_graph=True)

    attr = compute_grad_attention(store, B, T, pH, pW)[0].cpu().numpy()

    store.restore()
    store.clear()

    return attr, cls_p


# ═══════════════════════════════════════════════════════════════
#  Premium Visualization
# ═══════════════════════════════════════════════════════════════

DARK_BG = '#0D1117'
CARD_BG = '#161B22'
ACCENT  = '#FF6B6B'
ACCENT2 = '#4ECDC4'
TEXT_W  = '#E6EDF3'
TEXT_G  = '#8B949E'

def _norm(m):
    lo, hi = m.min(), m.max()
    return (m - lo) / (hi - lo + 1e-8)

def _overlay(frame, attr, alpha=0.55):
    h, w = frame.shape[:2]
    a = np.clip(cv2.resize(_norm(attr), (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
    hm = (cm.jet(a)[:, :, :3] * 255).astype(np.uint8)
    return cv2.addWeighted(frame, 1 - alpha, hm, alpha, 0), hm, a


def generate_fakest_frame_report(
    video_path, frames, frame_indices, video_fps,
    per_frame_scores, clip_results,
    fakest_idx, fakest_clip,
    attribution, cls_prob,
    out_dir='output/fakest_frame',
):
    """Generate publication-quality multi-panel visualization."""
    os.makedirs(out_dir, exist_ok=True)

    n = len(per_frame_scores)
    timestamps = [fi / video_fps for fi in frame_indices[:n]]

    # Find top-5 fakest frames
    top5_indices = np.argsort(per_frame_scores)[::-1][:5]

    # ── Figure Setup ──
    fig = plt.figure(figsize=(24, 16), facecolor=DARK_BG)
    gs = gridspec.GridSpec(
        3, 6, figure=fig,
        hspace=0.35, wspace=0.3,
        left=0.04, right=0.96, top=0.90, bottom=0.04,
    )

    # ── Title ──
    pred_label = "FAKE" if cls_prob > 0.45 else "REAL"
    title_color = ACCENT if pred_label == "FAKE" else ACCENT2
    fig.suptitle(
        f"FakeSTormer — Fakest Frame Analysis",
        fontsize=26, fontweight='bold', color=title_color,
        y=0.96,
    )
    fig.text(
        0.5, 0.925,
        f"{os.path.basename(video_path)}  •  {pred_label} ({cls_prob*100:.1f}%)  •  "
        f"Scanned {n} frames across {timestamps[-1]:.1f}s",
        ha='center', fontsize=14, color=TEXT_G,
    )

    # ══════════════════════════════════════════════════
    # ROW 1: Timeline of fake probability across video
    # ══════════════════════════════════════════════════
    ax_timeline = fig.add_subplot(gs[0, :])
    ax_timeline.set_facecolor(CARD_BG)

    # Color the bars by score intensity
    max_score = max(per_frame_scores.max(), 0.01)
    colors = plt.cm.RdYlGn_r(per_frame_scores / max_score)

    # Auto-adjust bar width based on number of frames
    if n > 1:
        bar_width = max(0.02, (timestamps[-1] / n) * 0.85)
    else:
        bar_width = 0.5

    bars = ax_timeline.bar(
        timestamps, per_frame_scores * 100,
        width=bar_width,
        color=colors, edgecolor='none', alpha=0.9,
    )

    # Highlight the fakest frame
    fakest_ts = timestamps[fakest_idx]
    ax_timeline.axvline(x=fakest_ts, color=ACCENT, linewidth=2, linestyle='--', alpha=0.8)
    ax_timeline.annotate(
        f'FAKEST\n{per_frame_scores[fakest_idx]*100:.1f}%',
        xy=(fakest_ts, per_frame_scores[fakest_idx] * 100),
        xytext=(fakest_ts, per_frame_scores[fakest_idx] * 100 + 8),
        ha='center', va='bottom',
        fontsize=12, fontweight='bold', color=ACCENT,
        arrowprops=dict(arrowstyle='->', color=ACCENT, lw=2),
        path_effects=[pe.withStroke(linewidth=3, foreground=DARK_BG)],
    )

    # Threshold line
    ax_timeline.axhline(y=45, color='#FFD93D', linewidth=1.5, linestyle=':', alpha=0.6)
    ax_timeline.text(
        timestamps[-1] * 0.98, 46,
        'Fake Threshold (45%)', ha='right', va='bottom',
        fontsize=9, color='#FFD93D', alpha=0.8,
    )

    ax_timeline.set_xlabel('Time (seconds)', fontsize=13, color=TEXT_G, labelpad=8)
    ax_timeline.set_ylabel('Fake Probability (%)', fontsize=13, color=TEXT_G, labelpad=8)
    ax_timeline.set_title(
        f'Temporal Fake Probability Timeline ({n} frames scanned)',
        fontsize=16, fontweight='bold', color=TEXT_W, pad=12,
    )
    ax_timeline.set_ylim(0, min(100, per_frame_scores.max() * 100 + 15))
    ax_timeline.set_xlim(-0.5, timestamps[-1] + 0.5)
    ax_timeline.tick_params(colors=TEXT_G)
    ax_timeline.spines['bottom'].set_color(TEXT_G)
    ax_timeline.spines['left'].set_color(TEXT_G)
    ax_timeline.spines['top'].set_visible(False)
    ax_timeline.spines['right'].set_visible(False)
    ax_timeline.grid(axis='y', alpha=0.15, color=TEXT_G)

    # ══════════════════════════════════════════════════
    # ROW 2: Fakest frame — Original + Heatmap + Overlay
    # ══════════════════════════════════════════════════

    # Determine which frame within the clip is the fakest
    clip_start = fakest_clip['start']
    frame_in_clip = fakest_idx - clip_start
    frame_in_clip = max(0, min(3, frame_in_clip))

    fakest_face = np.array(fakest_clip['face_frames'][frame_in_clip])
    fakest_attr = attribution[frame_in_clip]
    overlay_img, hm_img, hm_alpha = _overlay(fakest_face, fakest_attr)

    # 2a: Original frame
    ax_orig = fig.add_subplot(gs[1, 0:2])
    ax_orig.imshow(fakest_face)
    ax_orig.set_title(
        f'Fakest Frame (t = {fakest_ts:.2f}s)',
        fontsize=14, fontweight='bold', color=TEXT_W, pad=8,
    )
    ax_orig.axis('off')

    # 2b: Attribution heatmap
    ax_heat = fig.add_subplot(gs[1, 2:4])
    ax_heat.imshow(hm_img)
    ax_heat.set_title(
        'Gradient × Attention Heatmap',
        fontsize=14, fontweight='bold', color=TEXT_W, pad=8,
    )
    ax_heat.axis('off')

    # 2c: Overlay
    ax_over = fig.add_subplot(gs[1, 4:6])
    ax_over.imshow(overlay_img)
    ax_over.set_title(
        f'Attribution Overlay  •  {cls_prob*100:.1f}% Fake',
        fontsize=14, fontweight='bold', color=title_color, pad=8,
    )
    ax_over.axis('off')

    # ══════════════════════════════════════════════════
    # ROW 3: All 4 clip frames with heatmaps + Top-5 chart
    # ══════════════════════════════════════════════════

    # Show all 4 frames from the fakest clip with their heatmaps
    for i in range(4):
        ax = fig.add_subplot(gs[2, i])
        face_img = np.array(fakest_clip['face_frames'][i])
        attr_i = attribution[i]
        ov_i, _, _ = _overlay(face_img, attr_i)
        ax.imshow(ov_i)

        frame_global_idx = clip_start + i
        frame_ts = timestamps[frame_global_idx] if frame_global_idx < len(timestamps) else 0
        score_pct = fakest_clip['sp_scores'][i] * 100

        is_fakest = (frame_global_idx == fakest_idx)
        border_color = ACCENT if is_fakest else TEXT_G
        label_suffix = " ★ FAKEST" if is_fakest else ""

        ax.set_title(
            f'Frame @ {frame_ts:.2f}s  •  {score_pct:.1f}%{label_suffix}',
            fontsize=11, fontweight='bold',
            color=border_color, pad=6,
        )
        ax.axis('off')

        # Red border for fakest
        if is_fakest:
            for spine in ax.spines.values():
                spine.set_edgecolor(ACCENT)
                spine.set_linewidth(3)
                spine.set_visible(True)

    # Score distribution mini-chart
    ax_dist = fig.add_subplot(gs[2, 4:6])
    ax_dist.set_facecolor(CARD_BG)

    # Show top-5 fakest as horizontal bars
    top5_scores = per_frame_scores[top5_indices] * 100
    top5_times = [timestamps[i] for i in top5_indices]
    top5_labels = [f't = {t:.2f}s' for t in top5_times]
    top5_colors = [ACCENT if i == fakest_idx else '#58A6FF' for i in top5_indices]

    y_pos = np.arange(len(top5_indices))
    bars = ax_dist.barh(
        y_pos, top5_scores,
        color=top5_colors, edgecolor='white', linewidth=0.5, height=0.6,
    )
    ax_dist.set_yticks(y_pos)
    ax_dist.set_yticklabels(top5_labels, fontsize=11, color=TEXT_W)
    ax_dist.invert_yaxis()
    ax_dist.set_xlabel('Fake Probability (%)', fontsize=11, color=TEXT_G)
    ax_dist.set_title(
        'Top-5 Fakest Frames',
        fontsize=14, fontweight='bold', color=TEXT_W, pad=10,
    )

    # Add score labels on bars
    for bar, score in zip(bars, top5_scores):
        ax_dist.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f'{score:.1f}%', va='center', ha='left',
            fontsize=11, fontweight='bold', color=TEXT_W,
        )

    ax_dist.tick_params(colors=TEXT_G)
    ax_dist.spines['bottom'].set_color(TEXT_G)
    ax_dist.spines['left'].set_color(TEXT_G)
    ax_dist.spines['top'].set_visible(False)
    ax_dist.spines['right'].set_visible(False)

    # Save
    path = os.path.join(out_dir, 'fakest_frame_report.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=DARK_BG)
    plt.close(fig)
    print(f"[SAVED] {path}")

    # ── Also save standalone fakest frame + overlay ──
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), facecolor=DARK_BG)
    ax1.imshow(fakest_face)
    ax1.set_title(f'Fakest Frame (t = {fakest_ts:.2f}s)', fontsize=16, fontweight='bold', color=TEXT_W)
    ax1.axis('off')

    ax2.imshow(overlay_img)
    ax2.set_title(f'Attribution Overlay • {cls_prob*100:.1f}% Fake', fontsize=16, fontweight='bold', color=title_color)
    ax2.axis('off')

    fig2.suptitle(
        f'FakeSTormer — {pred_label} ({cls_prob*100:.1f}%)',
        fontsize=20, fontweight='bold', color=title_color, y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    path2 = os.path.join(out_dir, 'fakest_frame_standalone.png')
    fig2.savefig(path2, dpi=150, bbox_inches='tight', facecolor=DARK_BG)
    plt.close(fig2)
    print(f"[SAVED] {path2}")

    return path, path2


# ═══════════════════════════════════════════════════════════════
#  Main Pipeline
# ═══════════════════════════════════════════════════════════════

def run_fakest_frame_finder(video_path, model_key='c23', device=None,
                            target_fps=30, out_dir='output/fakest_frame'):
    """
    Full pipeline: extract all frames → scan with sliding window → find fakest → explain it.

    Args:
        video_path: path to video file
        model_key: 'c23' or 'c0' model variant
        device: 'cpu' or 'cuda' (auto-detected if None)
        target_fps: how many frames per second to sample
                    - 30 = every frame (thorough, slower)
                    - 1  = 1 frame per second (fast)
        out_dir: output directory for visualizations
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("=" * 60)
    print("  FakeSTormer — Fakest Frame Finder")
    print("=" * 60)

    # ── Step 1: Extract frames ──
    print(f"\n[STEP 1/4] Extracting frames at {target_fps} fps...")
    frames, frame_indices, video_fps, total_frame_count = extract_all_frames(
        video_path, target_fps=target_fps
    )

    n = len(frames)
    duration = total_frame_count / video_fps if video_fps > 0 else 0
    print(f"  Video duration: {duration:.1f}s")
    print(f"  Frames to scan: {n}")

    if n < 4:
        print(f"  [INFO] Only {n} frames — padding to 4")
        while len(frames) < 4:
            frames.append(frames[-1])
            frame_indices.append(frame_indices[-1])
        n = len(frames)

    # ── Step 2: Build model & scan all clips ──
    num_clips = max(1, n - 3)
    print(f"\n[STEP 2/4] Building model & scanning {num_clips} clips...")
    model = build_and_load(model_key, device)

    t0 = time.time()
    per_frame_scores, clip_results = scan_all_clips(model, frames, device)
    scan_time = time.time() - t0

    if len(clip_results) == 0:
        print("[ERROR] No faces detected in any frame. Cannot proceed.")
        sys.exit(1)

    print(f"  Scanned {len(clip_results)} clips in {scan_time:.1f}s")
    print(f"  Score range: {per_frame_scores.min()*100:.1f}% — {per_frame_scores.max()*100:.1f}%")

    # ── Step 3: Find the fakest frame ──
    fakest_idx = int(np.argmax(per_frame_scores))
    fakest_score = per_frame_scores[fakest_idx]
    fakest_ts = frame_indices[fakest_idx] / video_fps

    print(f"\n[STEP 3/4] Fakest frame identified!")
    print(f"  ★ Frame #{fakest_idx + 1} of {len(per_frame_scores)} at t = {fakest_ts:.2f}s")
    print(f"  ★ Fake probability: {fakest_score*100:.1f}%")

    # Find which clip contains this frame (pick the one with highest cls_score)
    best_clip = None
    best_clip_score = -1
    for cr in clip_results:
        if cr['start'] <= fakest_idx < cr['start'] + 4:
            if cr['cls_score'] > best_clip_score:
                best_clip_score = cr['cls_score']
                best_clip = cr

    if best_clip is None:
        # Fallback: use the clip with highest cls_score
        best_clip = max(clip_results, key=lambda x: x['cls_score'])
        print(f"  [WARN] Fakest frame not in any clip — using best overall clip")

    # ── Step 4: Run explainability on the fakest clip ──
    print(f"\n[STEP 4/4] Running Gradient × Attention explainability...")
    attribution, cls_prob = run_explainability_on_clip(
        model, best_clip['face_frames'], device
    )

    pred_label = "FAKE" if cls_prob > 0.45 else "REAL"
    print(f"  Prediction: {pred_label} ({cls_prob*100:.1f}%)")

    # Print per-frame summary table (limit to 30 rows for readability)
    timestamps = [fi / video_fps for fi in frame_indices]
    n_display = len(per_frame_scores)
    print(f"\n  {'Frame':<8} {'Time':<10} {'Fake %':<10} {'Status':<10}")
    print(f"  {'─'*8} {'─'*10} {'─'*10} {'─'*10}")

    if n_display <= 30:
        for i in range(n_display):
            marker = " ★ FAKEST" if i == fakest_idx else ""
            print(f"  {i+1:<8} {timestamps[i]:<10.2f} {per_frame_scores[i]*100:<10.1f} {marker}")
    else:
        # Show top 10, then ... , then bottom 5
        top_n = 10
        for i in range(top_n):
            marker = " ★ FAKEST" if i == fakest_idx else ""
            print(f"  {i+1:<8} {timestamps[i]:<10.2f} {per_frame_scores[i]*100:<10.1f} {marker}")
        print(f"  {'...':<8} {'...':<10} {'...':<10}")
        # Always show the fakest if not in top 10
        if fakest_idx >= top_n and fakest_idx < n_display - 5:
            print(f"  {fakest_idx+1:<8} {timestamps[fakest_idx]:<10.2f} {per_frame_scores[fakest_idx]*100:<10.1f}  ★ FAKEST")
            print(f"  {'...':<8} {'...':<10} {'...':<10}")
        for i in range(n_display - 5, n_display):
            marker = " ★ FAKEST" if i == fakest_idx else ""
            print(f"  {i+1:<8} {timestamps[i]:<10.2f} {per_frame_scores[i]*100:<10.1f} {marker}")

    # ── Generate visualizations ──
    print(f"\n  Generating visualizations...")
    path1, path2 = generate_fakest_frame_report(
        video_path, frames, frame_indices, video_fps,
        per_frame_scores, clip_results,
        fakest_idx, best_clip,
        attribution, cls_prob,
        out_dir=out_dir,
    )

    print(f"\n{'='*60}")
    print(f"  Done! Outputs saved to: {out_dir}/")
    print(f"    → fakest_frame_report.png     (full analysis)")
    print(f"    → fakest_frame_standalone.png  (just the frame)")
    print(f"{'='*60}")

    return {
        'fakest_idx': fakest_idx,
        'fakest_timestamp': fakest_ts,
        'fakest_score': fakest_score,
        'cls_prob': cls_prob,
        'prediction': pred_label,
        'per_frame_scores': per_frame_scores,
        'attribution': attribution,
        'scan_time': scan_time,
    }


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description='FakeSTormer — Find the fakest frame in a video',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Scan every frame at native fps (most thorough):
  python3 fakest_frame_finder.py --video video.mp4 --fps 30

  # Quick scan — 1 frame per second:
  python3 fakest_frame_finder.py --video video.mp4 --fps 1

  # Balanced — 5 frames per second:
  python3 fakest_frame_finder.py --video video.mp4 --fps 5
        """,
    )
    p.add_argument('--video', required=True, help='Path to input video file')
    p.add_argument('--model', default='c23', choices=['c23', 'c0'], help='Model variant')
    p.add_argument('--device', default=None, help='Force cpu or cuda')
    p.add_argument('--fps', type=float, default=30.0,
                   help='Frames per second to sample (default: 30). '
                        '30 = every frame, 1 = one per second.')
    p.add_argument('--output_dir', '-o', default='output/fakest_frame',
                   help='Output directory')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.video):
        print(f"[ERROR] Video not found: {args.video}")
        sys.exit(1)

    run_fakest_frame_finder(
        args.video,
        model_key=args.model,
        device=args.device,
        target_fps=args.fps,
        out_dir=args.output_dir,
    )


if __name__ == '__main__':
    main()
