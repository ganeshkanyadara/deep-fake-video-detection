#!/usr/bin/env python3
"""
FakeSTormer — Temporal Inference Pipeline
==========================================
Production-grade deepfake detection that processes an entire video with full
temporal coherence using the FakeSTormer (TimeSformer-based) model on
overlapping 4-frame clips.

Pipeline Steps:
   1. Frame Sampling       — extract at configurable FPS (default 10)
   2. Sliding Window       — T=4 overlapping clips, stride=1
   3. Model Inference      — cls_score + per-frame spatial scores per clip
   4. Score Aggregation    — average per-frame scores across overlapping clips
   5. Temporal Smoothing   — 1D Gaussian filter to reduce noise
   6. Peak Detection       — adaptive local-maxima with height/distance/prominence
   7. Segment Construction — expand peaks into temporal segments, top-K
   8. Representative Frames— argmax within each segment
   9. Explainability       — Gradient × Attention on best clip per segment
  10. Final Outputs        — video-level score, timestamps, frames, heatmaps

Constraints enforced:
  ✗ No sparse linspace sampling
  ✗ No non-overlapping clips
  ✗ No single-clip max for final decision
  ✓ Temporal consistency preserved throughout

Usage:
    python3 temporal_inference.py --video path/to/video.mp4
    python3 temporal_inference.py --video path/to/video.mp4 --fps 10 --top_k 3
    python3 temporal_inference.py --video path/to/video.mp4 --fps 15 --device cpu
"""

import os
import sys
import math
import argparse
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch

from inference import build_and_load, crop_faces, preprocess_frames, _single_forward


# ═══════════════════════════════════════════════════════════════
#  Data Structures
# ═══════════════════════════════════════════════════════════════

@dataclass
class ClipResult:
    """Result from a single 4-frame clip inference."""
    start_idx: int              # index of first frame in clip
    cls_score: float            # classification head probability
    sp_scores: np.ndarray       # per-frame spatial scores (4,)
    face_frames: list           # list of 4 face-cropped PIL Images
    hm: np.ndarray = None       # temporal heatmap (1, 1, 4, 14, 14)


@dataclass
class Segment:
    """A temporal segment around a detected peak."""
    start: int                  # first frame index (inclusive)
    end: int                    # last frame index (inclusive)
    peak_idx: int               # frame index of the peak
    peak_score: float           # smoothed score at the peak


@dataclass
class ExplainabilityResult:
    """Explainability output for a single representative frame."""
    frame_idx: int              # global frame index
    attribution: np.ndarray     # spatial attribution map (4, H, W) for the clip
    frame_attribution: np.ndarray  # single-frame attribution (H, W)
    cls_prob: float             # sigmoid probability from explainability pass
    face_image: np.ndarray      # face-cropped image as numpy array
    clip_result: ClipResult     # the clip used for explainability


@dataclass
class TemporalInferenceResult:
    """Complete output of the temporal inference pipeline."""
    # Video-level
    video_score: float                          # robust video-level prediction score
    video_label: str                            # "FAKE" or "REAL"
    video_fps: float                            # original video FPS
    duration: float                             # video duration in seconds

    # Frame-level
    raw_scores: np.ndarray                      # per-frame aggregated scores (N,)
    smoothed_scores: np.ndarray                 # Gaussian-smoothed scores (N,)
    frame_indices: list                         # original video frame indices
    timestamps: np.ndarray                      # per-frame timestamps in seconds

    # Segments
    segments: List[Segment]                     # top-K temporal segments
    peaks: np.ndarray                           # all detected peak indices

    # Representative frames
    representative_frames: List[Tuple[int, int, float]]  # (segment_idx, frame_idx, score)

    # Explainability
    explainability: List[ExplainabilityResult]   # per-segment explainability

    # Clip-level
    clip_results: List[ClipResult]              # all clip inference results

    # Metadata
    num_frames_sampled: int
    num_clips_scanned: int
    scan_time: float
    total_time: float


# ═══════════════════════════════════════════════════════════════
#  Step 1: Frame Sampling
# ═══════════════════════════════════════════════════════════════

def extract_frames_at_fps(video_path: str, target_fps: float = 10.0
                          ) -> Tuple[list, list, float, int]:
    """
    Extract frames from video at a target FPS rate, maintaining temporal
    order and uniform spacing.

    Args:
        video_path: path to the video file
        target_fps: desired frames per second (default 10)

    Returns:
        frames: list of PIL Images in temporal order
        frame_indices: list of original video frame indices
        video_fps: the video's native FPS
        total_frames: total frame count in the video
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps if video_fps > 0 else 0

    # Calculate sampling interval (never skip frames if target >= native)
    if target_fps >= video_fps:
        sample_interval = 1
    else:
        sample_interval = max(1, int(round(video_fps / target_fps)))

    effective_fps = min(target_fps, video_fps)
    print(f"  Video: {video_fps:.1f} fps, {total_frames} frames, {duration:.1f}s")
    print(f"  Sampling: 1 frame every {sample_interval} frames "
          f"(≈{effective_fps:.0f} fps)")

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
#  Step 2: Sliding Window Clip Generation
# ═══════════════════════════════════════════════════════════════

def generate_sliding_window_clips(num_frames: int, clip_size: int = 4,
                                  stride: int = 1) -> List[Tuple[int, ...]]:
    """
    Generate overlapping clip index tuples for sliding window inference.

    Example with num_frames=6, clip_size=4, stride=1:
        [(0,1,2,3), (1,2,3,4), (2,3,4,5)]

    Args:
        num_frames: total number of extracted frames
        clip_size: frames per clip (always 4 for FakeSTormer)
        stride: step between consecutive clips (1 for full overlap)

    Returns:
        List of index tuples, each of length clip_size
    """
    if num_frames < clip_size:
        # Single clip, pad with repeated last frame index
        return [tuple(min(i, num_frames - 1) for i in range(clip_size))]

    clips = []
    for start in range(0, num_frames - clip_size + 1, stride):
        clips.append(tuple(range(start, start + clip_size)))

    return clips


# ═══════════════════════════════════════════════════════════════
#  Step 3: Model Inference
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def run_clip_inference(model, frames: list, clip_indices: List[Tuple[int, ...]],
                       device: str, enlarge: float = 1.3,
                       progress_callback: Optional[Callable] = None
                       ) -> List[ClipResult]:
    """
    Run model inference on each overlapping 4-frame clip.

    For each clip:
      1. Extract the 4 frames by index
      2. Detect and crop faces (with fallback scale)
      3. Forward pass → cls_score + per-frame spatial scores
      4. Store results including face_frames for later explainability

    Args:
        model: loaded FakeSTormer model
        frames: list of all extracted PIL Images
        clip_indices: list of index tuples from generate_sliding_window_clips
        device: 'cpu' or 'cuda'
        enlarge: face bounding box enlargement factor
        progress_callback: optional fn(clip_idx, total_clips, message)

    Returns:
        List of ClipResult objects (clips where face detection failed are skipped)
    """
    results = []
    total_clips = len(clip_indices)

    for ci, indices in enumerate(clip_indices):
        # Progress reporting
        if progress_callback and ci % max(1, total_clips // 20) == 0:
            progress_callback(ci, total_clips,
                              f"Inferring clip {ci + 1}/{total_clips}...")

        # Gather clip frames
        clip_frames = [frames[i] for i in indices]

        # Pad if needed (shouldn't happen with proper clip generation)
        while len(clip_frames) < 4:
            clip_frames.append(clip_frames[-1])

        # Face detection with fallback scale
        face_frames = crop_faces(clip_frames, enlarge=enlarge, device=device)
        if len(face_frames) != 4:
            face_frames = crop_faces(clip_frames, enlarge=1.5, device=device)
        if len(face_frames) != 4:
            continue  # skip clips where face detection fails entirely

        # Forward pass
        sp, cls, hm = _single_forward(model, face_frames, device, crop_margin=15)
        cls_score = float(cls[0, 0])
        sp_scores = sp[0]  # (4,) per-frame spatial probabilities

        results.append(ClipResult(
            start_idx=indices[0],
            cls_score=cls_score,
            sp_scores=sp_scores,
            face_frames=face_frames,
            hm=hm,
        ))

    return results


# ═══════════════════════════════════════════════════════════════
#  Step 4: Frame-Level Score Aggregation
# ═══════════════════════════════════════════════════════════════

def aggregate_frame_scores(clip_results: List[ClipResult],
                           num_frames: int) -> np.ndarray:
    """
    Aggregate clip-level scores into per-frame scores by averaging
    contributions from all clips containing each frame.

    P(f_i) = mean(sp_score[j] for all clips j that contain frame i)

    Args:
        clip_results: list of ClipResult from run_clip_inference
        num_frames: total number of extracted frames

    Returns:
        np.ndarray of shape (num_frames,) — raw per-frame fake scores
    """
    score_sum = np.zeros(num_frames, dtype=np.float64)
    score_count = np.zeros(num_frames, dtype=np.float64)

    for cr in clip_results:
        for offset in range(4):
            fidx = cr.start_idx + offset
            if fidx < num_frames:
                score_sum[fidx] += cr.sp_scores[offset]
                score_count[fidx] += 1

    # Average where covered, leave zeros where no clip reached
    mask = score_count > 0
    score_sum[mask] /= score_count[mask]

    return score_sum


# ═══════════════════════════════════════════════════════════════
#  Step 5: Temporal Smoothing
# ═══════════════════════════════════════════════════════════════

def smooth_scores(raw_scores: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """
    Apply 1D Gaussian smoothing to frame-level scores to reduce
    temporal noise while preserving peak structure.

    Args:
        raw_scores: per-frame scores from aggregate_frame_scores
        sigma: standard deviation of the Gaussian kernel (default 2.0)

    Returns:
        np.ndarray of same shape — smoothed scores
    """
    if len(raw_scores) < 3:
        return raw_scores.copy()

    smoothed = gaussian_filter1d(raw_scores, sigma=sigma, mode='nearest')
    # Clamp to valid probability range
    return np.clip(smoothed, 0.0, 1.0)


# ═══════════════════════════════════════════════════════════════
#  Step 6: Adaptive Peak Detection
# ═══════════════════════════════════════════════════════════════

def detect_peaks(smoothed_scores: np.ndarray,
                 height: float = 0.6,
                 min_distance: int = 5,
                 prominence: float = 0.05) -> Tuple[np.ndarray, dict]:
    """
    Detect local maxima (peaks) in the smoothed score signal.
    Each peak represents a high-confidence fake region.

    Args:
        smoothed_scores: Gaussian-smoothed per-frame scores
        height: minimum peak height threshold (default 0.6)
        min_distance: minimum samples between peaks (default 5)
        prominence: minimum prominence to filter insignificant bumps

    Returns:
        peaks: array of peak frame indices
        properties: dict with 'peak_heights', 'prominences', etc.
    """
    peaks, properties = find_peaks(
        smoothed_scores,
        height=height,
        distance=min_distance,
        prominence=prominence,
    )

    if len(peaks) == 0:
        # Fallback: if no peaks meet criteria, find the global maximum
        # but only if the score is above a minimum threshold
        global_max = np.argmax(smoothed_scores)
        if smoothed_scores[global_max] > 0.3:
            peaks = np.array([global_max])
            properties = {
                'peak_heights': np.array([smoothed_scores[global_max]]),
                'prominences': np.array([smoothed_scores[global_max]]),
            }
        else:
            peaks = np.array([], dtype=int)
            properties = {
                'peak_heights': np.array([]),
                'prominences': np.array([]),
            }

    return peaks, properties


# ═══════════════════════════════════════════════════════════════
#  Step 7: Adaptive Segment Construction
# ═══════════════════════════════════════════════════════════════

def build_segments(smoothed_scores: np.ndarray,
                   peaks: np.ndarray,
                   segment_threshold: float = 0.4,
                   top_k: int = 3) -> List[Segment]:
    """
    For each detected peak, expand left/right until the score drops
    below a threshold to form a temporal segment. Merge overlapping
    segments, rank by peak score, and keep top-K.

    Args:
        smoothed_scores: Gaussian-smoothed frame-level scores
        peaks: array of peak frame indices
        segment_threshold: score threshold for segment boundaries
        top_k: maximum number of segments to return

    Returns:
        List of top-K Segment objects, ranked by peak_score descending
    """
    if len(peaks) == 0:
        return []

    n = len(smoothed_scores)
    raw_segments = []

    for peak in peaks:
        # Expand left
        left = peak
        while left > 0 and smoothed_scores[left - 1] >= segment_threshold:
            left -= 1

        # Expand right
        right = peak
        while right < n - 1 and smoothed_scores[right + 1] >= segment_threshold:
            right += 1

        raw_segments.append(Segment(
            start=left,
            end=right,
            peak_idx=int(peak),
            peak_score=float(smoothed_scores[peak]),
        ))

    # Merge overlapping segments
    raw_segments.sort(key=lambda s: s.start)
    merged = [raw_segments[0]]
    for seg in raw_segments[1:]:
        prev = merged[-1]
        if seg.start <= prev.end + 1:
            # Merge: pick the higher peak
            if seg.peak_score > prev.peak_score:
                merged[-1] = Segment(
                    start=min(prev.start, seg.start),
                    end=max(prev.end, seg.end),
                    peak_idx=seg.peak_idx,
                    peak_score=seg.peak_score,
                )
            else:
                merged[-1] = Segment(
                    start=min(prev.start, seg.start),
                    end=max(prev.end, seg.end),
                    peak_idx=prev.peak_idx,
                    peak_score=prev.peak_score,
                )
        else:
            merged.append(seg)

    # Sort by peak score descending, keep top-K
    merged.sort(key=lambda s: s.peak_score, reverse=True)
    return merged[:top_k]


# ═══════════════════════════════════════════════════════════════
#  Step 8: Representative Frame Selection
# ═══════════════════════════════════════════════════════════════

def select_representative_frames(
    segments: List[Segment],
    smoothed_scores: np.ndarray,
) -> List[Tuple[int, int, float]]:
    """
    For each segment, select the frame with the maximum smoothed score
    (argmax) as the representative "fakest frame".

    Args:
        segments: list of Segment objects
        smoothed_scores: Gaussian-smoothed per-frame scores

    Returns:
        List of (segment_index, frame_index, score) tuples
    """
    representatives = []
    for seg_idx, seg in enumerate(segments):
        region = smoothed_scores[seg.start : seg.end + 1]
        local_argmax = int(np.argmax(region))
        frame_idx = seg.start + local_argmax
        score = float(smoothed_scores[frame_idx])
        representatives.append((seg_idx, frame_idx, score))

    return representatives


# ═══════════════════════════════════════════════════════════════
#  Step 9: Explainability
# ═══════════════════════════════════════════════════════════════

def compute_segment_explainability(
    model,
    clip_results: List[ClipResult],
    representative_frames: List[Tuple[int, int, float]],
    device: str,
    crop_margin: int = 15,
) -> List[ExplainabilityResult]:
    """
    For each selected representative frame:
      1. Find the best clip containing that frame (highest cls_score)
      2. Compute Gradient × Attention attribution
      3. Generate a spatial heatmap aligned to the frame

    Args:
        model: loaded FakeSTormer model
        clip_results: all clip inference results
        representative_frames: (seg_idx, frame_idx, score) tuples
        device: 'cpu' or 'cuda'
        crop_margin: preprocessing margin

    Returns:
        List of ExplainabilityResult objects
    """
    from explainability import AttentionStore, compute_grad_attention

    results = []

    for seg_idx, frame_idx, score in representative_frames:
        # Find the best clip (highest cls_score) containing this frame
        best_clip = None
        best_cls = -1.0
        for cr in clip_results:
            clip_end = cr.start_idx + 3
            if cr.start_idx <= frame_idx <= clip_end:
                if cr.cls_score > best_cls:
                    best_cls = cr.cls_score
                    best_clip = cr

        if best_clip is None:
            # Fallback: use the clip with the globally highest cls_score
            best_clip = max(clip_results, key=lambda c: c.cls_score)
            print(f"  [WARN] Frame {frame_idx} not in any clip; "
                  f"using best global clip (start={best_clip.start_idx})")

        # Determine which position within the clip this frame occupies
        frame_in_clip = max(0, min(3, frame_idx - best_clip.start_idx))

        # Run Gradient × Attention
        inp = preprocess_frames(best_clip.face_frames,
                                crop_margin=crop_margin).to(device)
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
            score_val = out['cls'].squeeze()
            score_val.backward(retain_graph=True)

        attribution = compute_grad_attention(store, B, T, pH, pW)[0].cpu().numpy()

        store.restore()
        store.clear()

        # Extract the frame-specific attribution
        frame_attr = attribution[frame_in_clip]
        face_image = np.array(best_clip.face_frames[frame_in_clip])

        results.append(ExplainabilityResult(
            frame_idx=frame_idx,
            attribution=attribution,
            frame_attribution=frame_attr,
            cls_prob=cls_p,
            face_image=face_image,
            clip_result=best_clip,
        ))

        print(f"  ✓ Segment {seg_idx}: frame {frame_idx} → "
              f"cls={cls_p:.3f}, clip_start={best_clip.start_idx}")

    return results


# ═══════════════════════════════════════════════════════════════
#  Step 10: Video-Level Score & Final Outputs
# ═══════════════════════════════════════════════════════════════

def compute_video_score(clip_results: List[ClipResult],
                        top_k: int = 3,
                        percentile: float = 90.0) -> float:
    """
    Compute a robust video-level prediction score.

    Uses the mean of the top-K clip cls_scores as the primary metric,
    with a percentile-based fallback for robustness.

    Args:
        clip_results: all ClipResult objects
        top_k: number of top clips to average
        percentile: fallback percentile if fewer than top_k clips

    Returns:
        float — video-level fake probability in [0, 1]
    """
    if not clip_results:
        return 0.0

    cls_scores = sorted([cr.cls_score for cr in clip_results], reverse=True)

    # Mean of top-K
    top_k_mean = np.mean(cls_scores[:min(top_k, len(cls_scores))])

    # Percentile-based (e.g., 90th percentile)
    pct_score = float(np.percentile(cls_scores, percentile))

    # Use the maximum of both for robustness
    return max(top_k_mean, pct_score)


# ═══════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════

# Color palette
DARK_BG   = '#0D1117'
CARD_BG   = '#161B22'
ACCENT    = '#FF6B6B'
ACCENT2   = '#4ECDC4'
ACCENT3   = '#58A6FF'
GOLD      = '#FFD93D'
TEXT_W    = '#E6EDF3'
TEXT_G    = '#8B949E'

# Segment colors for multi-segment highlighting
SEGMENT_COLORS = ['#FF6B6B', '#4ECDC4', '#FFD93D', '#58A6FF', '#C084FC']


def _norm(m):
    """Min-max normalize array to [0, 1]."""
    lo, hi = m.min(), m.max()
    return (m - lo) / (hi - lo + 1e-8)


def _overlay(frame, attr, alpha=0.55):
    """Create heatmap overlay on a frame."""
    h, w = frame.shape[:2]
    a = np.clip(cv2.resize(_norm(attr), (w, h),
                           interpolation=cv2.INTER_CUBIC), 0, 1)
    hm = (cm.jet(a)[:, :, :3] * 255).astype(np.uint8)
    blended = cv2.addWeighted(frame, 1 - alpha, hm, alpha, 0)
    return blended, hm, a


def generate_temporal_report(
    result: TemporalInferenceResult,
    video_path: str,
    out_dir: str = 'output/temporal_inference',
) -> List[str]:
    """
    Generate publication-quality multi-panel visualization.

    Panel layout:
      Row 1: Full temporal timeline (raw + smoothed, peaks, segments)
      Row 2: Top-K representative frames with heatmap overlays
      Row 3: Clip context for each representative (4 frames per clip)

    Returns:
        List of saved file paths
    """
    os.makedirs(out_dir, exist_ok=True)
    saved_files = []

    n = len(result.smoothed_scores)
    num_segments = len(result.segments)
    num_repr = len(result.representative_frames)

    if num_repr == 0:
        print("[WARN] No representative frames to visualize.")
        return saved_files

    # ── Figure Setup ──
    n_cols = max(num_repr * 4, 8)
    fig = plt.figure(figsize=(28, 22), facecolor=DARK_BG)
    gs = gridspec.GridSpec(
        4, n_cols, figure=fig,
        hspace=0.40, wspace=0.35,
        left=0.04, right=0.96, top=0.90, bottom=0.03,
    )

    # ── Title ──
    title_color = ACCENT if result.video_label == "FAKE" else ACCENT2
    fig.suptitle(
        f"FakeSTormer — Temporal Deepfake Analysis",
        fontsize=26, fontweight='bold', color=title_color, y=0.96,
    )
    fig.text(
        0.5, 0.925,
        f"{os.path.basename(video_path)}  •  "
        f"{result.video_label} ({result.video_score * 100:.1f}%)  •  "
        f"{n} frames  •  {result.duration:.1f}s  •  "
        f"{num_segments} segment{'s' if num_segments != 1 else ''}  •  "
        f"{result.scan_time:.1f}s scan",
        ha='center', fontsize=13, color=TEXT_G,
    )

    # ══════════════════════════════════════════════════
    # ROW 1: Temporal Timeline
    # ══════════════════════════════════════════════════
    ax_tl = fig.add_subplot(gs[0, :])
    ax_tl.set_facecolor(CARD_BG)

    ts = result.timestamps

    # Raw scores as faint bars
    max_score = max(result.raw_scores.max(), result.smoothed_scores.max(), 0.01)
    bar_width = max(0.02, (ts[-1] / n) * 0.8) if n > 1 else 0.5
    raw_colors = plt.cm.RdYlGn_r(result.raw_scores / max_score)
    ax_tl.bar(ts, result.raw_scores * 100, width=bar_width,
              color=raw_colors, edgecolor='none', alpha=0.35, label='Raw scores')

    # Smoothed curve
    ax_tl.plot(ts, result.smoothed_scores * 100, color=ACCENT3, linewidth=2.5,
               alpha=0.9, label='Smoothed', zorder=5)

    # Segment shading
    for si, seg in enumerate(result.segments):
        color = SEGMENT_COLORS[si % len(SEGMENT_COLORS)]
        seg_start_t = ts[seg.start]
        seg_end_t = ts[seg.end]
        ax_tl.axvspan(seg_start_t, seg_end_t, alpha=0.15, color=color,
                       zorder=2)
        ax_tl.axvline(x=ts[seg.peak_idx], color=color, linewidth=2,
                       linestyle='--', alpha=0.8, zorder=6)

    # Peak markers
    for si, (seg_idx, fidx, score) in enumerate(result.representative_frames):
        color = SEGMENT_COLORS[si % len(SEGMENT_COLORS)]
        ax_tl.plot(ts[fidx], score * 100, 'v', color=color, markersize=14,
                   zorder=7, markeredgecolor='white', markeredgewidth=1.5)
        ax_tl.annotate(
            f'#{si + 1}\n{score * 100:.1f}%',
            xy=(ts[fidx], score * 100),
            xytext=(ts[fidx], score * 100 + 8),
            ha='center', va='bottom', fontsize=10, fontweight='bold',
            color=color,
            arrowprops=dict(arrowstyle='->', color=color, lw=1.5),
            path_effects=[pe.withStroke(linewidth=2.5, foreground=DARK_BG)],
        )

    # Threshold lines
    ax_tl.axhline(y=60, color=GOLD, linewidth=1.5, linestyle=':', alpha=0.5)
    ax_tl.text(ts[-1] * 0.98, 61, 'Peak Threshold (60%)', ha='right',
               va='bottom', fontsize=9, color=GOLD, alpha=0.7)
    ax_tl.axhline(y=40, color='#FF9F43', linewidth=1, linestyle=':', alpha=0.4)
    ax_tl.text(ts[-1] * 0.98, 41, 'Segment Boundary (40%)', ha='right',
               va='bottom', fontsize=9, color='#FF9F43', alpha=0.6)

    ax_tl.set_xlabel('Time (seconds)', fontsize=13, color=TEXT_G, labelpad=8)
    ax_tl.set_ylabel('Fake Probability (%)', fontsize=13, color=TEXT_G, labelpad=8)
    ax_tl.set_title(
        f'Temporal Fake Score Timeline — {n} frames, '
        f'{result.num_clips_scanned} clips scanned',
        fontsize=16, fontweight='bold', color=TEXT_W, pad=12,
    )
    ax_tl.set_ylim(0, min(100, max_score * 100 + 18))
    ax_tl.set_xlim(-0.3, ts[-1] + 0.3)
    ax_tl.legend(loc='upper left', fontsize=11, facecolor=CARD_BG,
                 edgecolor=TEXT_G, labelcolor=TEXT_W)
    ax_tl.tick_params(colors=TEXT_G)
    for spine in ['bottom', 'left']:
        ax_tl.spines[spine].set_color(TEXT_G)
    for spine in ['top', 'right']:
        ax_tl.spines[spine].set_visible(False)
    ax_tl.grid(axis='y', alpha=0.12, color=TEXT_G)

    # ══════════════════════════════════════════════════
    # ROW 2: Representative frames — Original + Overlay
    # ══════════════════════════════════════════════════
    cols_per_repr = max(1, n_cols // max(num_repr, 1))

    for ri, expl in enumerate(result.explainability):
        col_start = ri * cols_per_repr
        col_end = min(col_start + cols_per_repr, n_cols)
        half = (col_end - col_start) // 2

        color = SEGMENT_COLORS[ri % len(SEGMENT_COLORS)]
        seg = result.segments[ri]
        seg_ts = result.timestamps[expl.frame_idx]

        # Original face
        ax_face = fig.add_subplot(gs[1, col_start: col_start + half])
        ax_face.imshow(expl.face_image)
        ax_face.set_title(
            f'#{ri + 1} Original  •  t={seg_ts:.2f}s',
            fontsize=12, fontweight='bold', color=color, pad=6,
        )
        ax_face.axis('off')

        # Overlay
        ax_ov = fig.add_subplot(gs[1, col_start + half: col_end])
        overlay_img, _, _ = _overlay(expl.face_image, expl.frame_attribution)
        ax_ov.imshow(overlay_img)
        ax_ov.set_title(
            f'Grad×Attn  •  {expl.cls_prob * 100:.1f}% Fake',
            fontsize=12, fontweight='bold', color=color, pad=6,
        )
        ax_ov.axis('off')

    # ══════════════════════════════════════════════════
    # ROW 3: Score distribution + segment details
    # ══════════════════════════════════════════════════
    # Left half: score distribution
    ax_dist = fig.add_subplot(gs[2, : n_cols // 2])
    ax_dist.set_facecolor(CARD_BG)

    if num_repr > 0:
        repr_labels = []
        repr_scores = []
        repr_colors = []
        for ri, (_, fidx, sc) in enumerate(result.representative_frames):
            repr_labels.append(f'#{ri + 1} t={result.timestamps[fidx]:.2f}s')
            repr_scores.append(sc * 100)
            repr_colors.append(SEGMENT_COLORS[ri % len(SEGMENT_COLORS)])

        y_pos = np.arange(len(repr_labels))
        bars = ax_dist.barh(y_pos, repr_scores,
                            color=repr_colors, edgecolor='white',
                            linewidth=0.5, height=0.6)
        ax_dist.set_yticks(y_pos)
        ax_dist.set_yticklabels(repr_labels, fontsize=11, color=TEXT_W)
        ax_dist.invert_yaxis()

        for bar, score in zip(bars, repr_scores):
            ax_dist.text(bar.get_width() + 0.8,
                         bar.get_y() + bar.get_height() / 2,
                         f'{score:.1f}%', va='center', ha='left',
                         fontsize=11, fontweight='bold', color=TEXT_W)

    ax_dist.set_xlabel('Fake Score (%)', fontsize=11, color=TEXT_G)
    ax_dist.set_title('Top-K Fakest Segments',
                      fontsize=14, fontweight='bold', color=TEXT_W, pad=10)
    ax_dist.tick_params(colors=TEXT_G)
    for spine in ['bottom', 'left']:
        ax_dist.spines[spine].set_color(TEXT_G)
    for spine in ['top', 'right']:
        ax_dist.spines[spine].set_visible(False)

    # Right half: video-level summary card
    ax_card = fig.add_subplot(gs[2, n_cols // 2:])
    ax_card.set_facecolor(CARD_BG)
    ax_card.axis('off')

    summary_text = (
        f"VIDEO-LEVEL SUMMARY\n"
        f"{'─' * 40}\n"
        f"Prediction:   {result.video_label}\n"
        f"Video Score:  {result.video_score * 100:.1f}%\n"
        f"Duration:     {result.duration:.1f}s\n"
        f"Frames:       {result.num_frames_sampled}\n"
        f"Clips:        {result.num_clips_scanned}\n"
        f"Segments:     {num_segments}\n"
        f"Scan Time:    {result.scan_time:.1f}s\n"
        f"Total Time:   {result.total_time:.1f}s\n"
        f"{'─' * 40}\n"
    )
    ax_card.text(0.1, 0.95, summary_text,
                 transform=ax_card.transAxes, fontsize=13,
                 color=TEXT_W, fontfamily='monospace',
                 verticalalignment='top',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor=DARK_BG,
                           edgecolor=TEXT_G, alpha=0.8))

    # ══════════════════════════════════════════════════
    # ROW 4: Clip context frames for each segment
    # ══════════════════════════════════════════════════
    clip_cols = n_cols // max(num_repr, 1)
    for ri, expl in enumerate(result.explainability):
        clip_cr = expl.clip_result
        frame_in_clip = max(0, min(3, expl.frame_idx - clip_cr.start_idx))

        for ci in range(4):
            col_idx = ri * clip_cols + ci
            if col_idx >= n_cols:
                break
            ax_cf = fig.add_subplot(gs[3, col_idx])
            face_img = np.array(clip_cr.face_frames[ci])
            attr_i = expl.attribution[ci]
            ov_i, _, _ = _overlay(face_img, attr_i)
            ax_cf.imshow(ov_i)

            g_idx = clip_cr.start_idx + ci
            sp_pct = clip_cr.sp_scores[ci] * 100
            is_repr = (ci == frame_in_clip)
            color = SEGMENT_COLORS[ri % len(SEGMENT_COLORS)] if is_repr else TEXT_G
            star = ' ★' if is_repr else ''

            if g_idx < len(result.timestamps):
                t_val = result.timestamps[g_idx]
                ax_cf.set_title(
                    f't={t_val:.2f}s  •  {sp_pct:.1f}%{star}',
                    fontsize=10, fontweight='bold', color=color, pad=4,
                )
            ax_cf.axis('off')

    # Save
    path = os.path.join(out_dir, 'temporal_analysis_report.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=DARK_BG)
    plt.close(fig)
    print(f"[SAVED] {path}")
    saved_files.append(path)

    # ── Standalone per-segment overlays ──
    for ri, expl in enumerate(result.explainability):
        seg_ts = result.timestamps[expl.frame_idx]
        color = SEGMENT_COLORS[ri % len(SEGMENT_COLORS)]

        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), facecolor=DARK_BG)
        ax1.imshow(expl.face_image)
        ax1.set_title(f'Segment #{ri + 1} — t={seg_ts:.2f}s',
                      fontsize=16, fontweight='bold', color=TEXT_W)
        ax1.axis('off')

        overlay_img, _, _ = _overlay(expl.face_image, expl.frame_attribution)
        ax2.imshow(overlay_img)
        ax2.set_title(f'Gradient × Attention  •  {expl.cls_prob * 100:.1f}% Fake',
                      fontsize=16, fontweight='bold', color=color)
        ax2.axis('off')

        fig2.suptitle(
            f'FakeSTormer — Segment #{ri + 1}: '
            f'{result.video_label} ({expl.cls_prob * 100:.1f}%)',
            fontsize=20, fontweight='bold', color=title_color, y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        path2 = os.path.join(out_dir, f'segment_{ri + 1}_overlay.png')
        fig2.savefig(path2, dpi=150, bbox_inches='tight', facecolor=DARK_BG)
        plt.close(fig2)
        print(f"[SAVED] {path2}")
        saved_files.append(path2)

    return saved_files


# ═══════════════════════════════════════════════════════════════
#  Main Pipeline Orchestrator
# ═══════════════════════════════════════════════════════════════

def run_temporal_inference(
    video_path: str,
    model_key: str = 'c23',
    device: str = None,
    target_fps: float = 10.0,
    top_k: int = 3,
    smooth_sigma: float = 2.0,
    peak_height: float = 0.6,
    peak_distance: int = 5,
    peak_prominence: float = 0.05,
    segment_threshold: float = 0.4,
    threshold: float = 0.45,
    out_dir: str = 'output/temporal_inference',
    progress_callback: Optional[Callable] = None,
) -> TemporalInferenceResult:
    """
    Full temporal inference pipeline — single entry point.

    Wires together all 10 steps:
      1. Frame sampling → 2. Clip generation → 3. Inference →
      4. Score aggregation → 5. Smoothing → 6. Peak detection →
      7. Segment construction → 8. Representative selection →
      9. Explainability → 10. Final output

    Args:
        video_path: path to video file
        model_key: 'c23' or 'c0' model variant
        device: 'cpu' or 'cuda' (auto-detected if None)
        target_fps: frames per second to sample (default 10)
        top_k: number of top segments to report (default 3)
        smooth_sigma: Gaussian smoothing sigma (default 2.0)
        peak_height: minimum peak height threshold (default 0.6)
        peak_distance: minimum distance between peaks (default 5)
        peak_prominence: minimum peak prominence (default 0.05)
        segment_threshold: score threshold for segment boundaries (default 0.4)
        threshold: classification threshold for FAKE/REAL (default 0.45)
        out_dir: output directory for visualizations
        progress_callback: optional fn(step, total_steps, message)

    Returns:
        TemporalInferenceResult with all outputs
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    t_start = time.time()

    print("═" * 65)
    print("  FakeSTormer — Temporal Deepfake Inference Pipeline")
    print("═" * 65)

    # ── Step 1: Frame Sampling ──
    print(f"\n[STEP 1/9] Extracting frames at {target_fps} fps...")
    if progress_callback:
        progress_callback(1, 9, "Extracting frames...")

    frames, frame_indices, video_fps, total_frame_count = \
        extract_frames_at_fps(video_path, target_fps=target_fps)

    n = len(frames)
    duration = total_frame_count / video_fps if video_fps > 0 else 0

    if n < 4:
        print(f"  [INFO] Only {n} frames — padding to 4")
        while len(frames) < 4:
            frames.append(frames[-1])
            frame_indices.append(frame_indices[-1])
        n = len(frames)

    print(f"  Duration: {duration:.1f}s  |  Frames to process: {n}")

    # ── Step 2: Sliding Window Clips ──
    print(f"\n[STEP 2/9] Generating overlapping clips (T=4, stride=1)...")
    if progress_callback:
        progress_callback(2, 9, "Generating clips...")

    clip_indices = generate_sliding_window_clips(n, clip_size=4, stride=1)
    print(f"  Generated {len(clip_indices)} overlapping clips")

    # ── Step 3: Model Inference ──
    print(f"\n[STEP 3/9] Building model & running clip inference...")
    if progress_callback:
        progress_callback(3, 9, "Loading model...")

    model = build_and_load(model_key, device)

    def _clip_progress(ci, total, msg):
        if progress_callback:
            progress_callback(3, 9, msg)

    t_scan = time.time()
    clip_results = run_clip_inference(
        model, frames, clip_indices, device,
        progress_callback=_clip_progress,
    )
    scan_time = time.time() - t_scan

    if not clip_results:
        print("[ERROR] No faces detected in any clip. Cannot proceed.")
        sys.exit(1)

    print(f"  Scanned {len(clip_results)} clips in {scan_time:.1f}s")
    print(f"  ({len(clip_indices) - len(clip_results)} clips skipped: "
          f"face detection failed)")

    # ── Step 4: Frame-Level Score Aggregation ──
    print(f"\n[STEP 4/9] Aggregating frame-level scores...")
    if progress_callback:
        progress_callback(4, 9, "Aggregating scores...")

    raw_scores = aggregate_frame_scores(clip_results, n)
    print(f"  Raw score range: {raw_scores.min() * 100:.1f}% — "
          f"{raw_scores.max() * 100:.1f}%")

    # ── Step 5: Temporal Smoothing ──
    print(f"\n[STEP 5/9] Applying Gaussian smoothing (σ={smooth_sigma})...")
    if progress_callback:
        progress_callback(5, 9, "Smoothing scores...")

    smoothed = smooth_scores(raw_scores, sigma=smooth_sigma)
    print(f"  Smoothed range: {smoothed.min() * 100:.1f}% — "
          f"{smoothed.max() * 100:.1f}%")

    # ── Step 6: Peak Detection ──
    print(f"\n[STEP 6/9] Detecting peaks (height≥{peak_height}, "
          f"prominence≥{peak_prominence})...")
    if progress_callback:
        progress_callback(6, 9, "Detecting peaks...")

    timestamps = np.array([fi / video_fps for fi in frame_indices[:n]])
    peaks, peak_props = detect_peaks(
        smoothed, height=peak_height,
        min_distance=peak_distance,
        prominence=peak_prominence,
    )
    print(f"  Found {len(peaks)} peaks")
    for pi, pk in enumerate(peaks):
        print(f"    Peak {pi + 1}: frame {pk}, t={timestamps[pk]:.2f}s, "
              f"score={smoothed[pk] * 100:.1f}%")

    # ── Step 7: Segment Construction ──
    print(f"\n[STEP 7/9] Building segments (threshold={segment_threshold}, "
          f"top-K={top_k})...")
    if progress_callback:
        progress_callback(7, 9, "Building segments...")

    segments = build_segments(smoothed, peaks,
                              segment_threshold=segment_threshold,
                              top_k=top_k)
    print(f"  Built {len(segments)} segments")
    for si, seg in enumerate(segments):
        print(f"    Segment {si + 1}: frames [{seg.start}–{seg.end}] "
              f"({timestamps[seg.start]:.2f}s–{timestamps[seg.end]:.2f}s), "
              f"peak at {seg.peak_idx} ({seg.peak_score * 100:.1f}%)")

    # ── Step 8: Representative Frames ──
    print(f"\n[STEP 8/9] Selecting representative frames...")
    if progress_callback:
        progress_callback(8, 9, "Selecting representative frames...")

    representative_frames = select_representative_frames(segments, smoothed)
    for si, (seg_idx, fidx, sc) in enumerate(representative_frames):
        print(f"    Rep #{si + 1}: frame {fidx} at t={timestamps[fidx]:.2f}s "
              f"(score={sc * 100:.1f}%)")

    # ── Step 9: Explainability ──
    print(f"\n[STEP 9/9] Running Gradient × Attention explainability on "
          f"{len(representative_frames)} segments...")
    if progress_callback:
        progress_callback(9, 9, "Computing explainability...")

    explainability_results = compute_segment_explainability(
        model, clip_results, representative_frames, device,
    )

    # ── Step 10: Video-Level Score ──
    video_score = compute_video_score(clip_results, top_k=top_k)
    video_label = "FAKE" if video_score > threshold else "REAL"
    total_time = time.time() - t_start

    print(f"\n{'─' * 65}")
    print(f"  VIDEO-LEVEL RESULT: {video_label}  "
          f"({video_score * 100:.1f}%)")
    print(f"  Total time: {total_time:.1f}s")
    print(f"{'─' * 65}")

    # Build result
    result = TemporalInferenceResult(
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

    # ── Generate visualizations ──
    print(f"\n  Generating visualizations...")
    saved = generate_temporal_report(result, video_path, out_dir=out_dir)

    print(f"\n{'═' * 65}")
    print(f"  Done! {len(saved)} files saved to: {out_dir}/")
    print(f"{'═' * 65}")

    return result


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description='FakeSTormer — Temporal Deepfake Inference Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard 10 fps scan with top-3 segments:
  python3 temporal_inference.py --video video.mp4

  # Faster scan at 5 fps:
  python3 temporal_inference.py --video video.mp4 --fps 5

  # Thorough scan at 15 fps with top-5 segments:
  python3 temporal_inference.py --video video.mp4 --fps 15 --top_k 5

  # Use c0 model on GPU:
  python3 temporal_inference.py --video video.mp4 --model c0 --device cuda
        """,
    )
    p.add_argument('--video', '-v', required=True,
                   help='Path to input video file')
    p.add_argument('--model', '-m', default='c23', choices=['c23', 'c0'],
                   help='Model variant (default: c23)')
    p.add_argument('--device', '-d', default=None,
                   help='Force cpu or cuda (auto-detect if omitted)')
    p.add_argument('--fps', type=float, default=10.0,
                   help='Frames per second to sample (default: 10)')
    p.add_argument('--top_k', '-k', type=int, default=3,
                   help='Number of top segments to report (default: 3)')
    p.add_argument('--smooth_sigma', type=float, default=2.0,
                   help='Gaussian smoothing sigma (default: 2.0)')
    p.add_argument('--peak_height', type=float, default=0.6,
                   help='Minimum peak height (default: 0.6)')
    p.add_argument('--segment_threshold', type=float, default=0.4,
                   help='Segment boundary threshold (default: 0.4)')
    p.add_argument('--threshold', '-t', type=float, default=0.45,
                   help='FAKE/REAL classification threshold (default: 0.45)')
    p.add_argument('--output_dir', '-o', default='output/temporal_inference',
                   help='Output directory (default: output/temporal_inference)')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.video):
        print(f"[ERROR] Video not found: {args.video}")
        sys.exit(1)

    result = run_temporal_inference(
        video_path=args.video,
        model_key=args.model,
        device=args.device,
        target_fps=args.fps,
        top_k=args.top_k,
        smooth_sigma=args.smooth_sigma,
        peak_height=args.peak_height,
        segment_threshold=args.segment_threshold,
        threshold=args.threshold,
        out_dir=args.output_dir,
    )

    # Print structured summary
    print(f"\n{'═' * 65}")
    print(f"  STRUCTURED OUTPUT SUMMARY")
    print(f"{'═' * 65}")
    print(f"  Video Score:          {result.video_score * 100:.2f}%")
    print(f"  Video Label:          {result.video_label}")
    print(f"  Frames Sampled:       {result.num_frames_sampled}")
    print(f"  Clips Scanned:        {result.num_clips_scanned}")
    print(f"  Segments Found:       {len(result.segments)}")
    print(f"  Peaks Detected:       {len(result.peaks)}")
    print()
    for si, seg in enumerate(result.segments):
        rep = result.representative_frames[si]
        expl = result.explainability[si]
        print(f"  Segment #{si + 1}:")
        print(f"    Time Range:     {result.timestamps[seg.start]:.2f}s – "
              f"{result.timestamps[seg.end]:.2f}s")
        print(f"    Peak Frame:     {seg.peak_idx} (score={seg.peak_score * 100:.1f}%)")
        print(f"    Representative: frame {rep[1]} "
              f"(score={rep[2] * 100:.1f}%)")
        print(f"    Explainability: cls_prob={expl.cls_prob * 100:.1f}%")
    print(f"{'═' * 65}")


if __name__ == '__main__':
    main()
