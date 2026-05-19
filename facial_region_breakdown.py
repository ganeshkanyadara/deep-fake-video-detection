#!/usr/bin/env python3
"""
FakeSTormer — Facial Region Attribution Breakdown
===================================================
Auto-segments a face into anatomical regions (eyes, nose, mouth, forehead, chin,
left cheek, right cheek) using MediaPipe Face Mesh landmarks, then quantifies
model attribution (from Gradient × Attention) per region.

Produces:
  1. Per-frame bar charts showing % attribution per facial region
  2. Averaged (across frames) bar chart — the "headline" visualization
  3. Annotated face images showing region boundaries + attribution overlay
  4. A combined multi-panel publication-quality figure

Usage:
    python facial_region_breakdown.py --video path/to/video.mp4
    python facial_region_breakdown.py --video path/to/video.mp4 --model c0
    python facial_region_breakdown.py --video path/to/video.mp4 --method grad_att
"""

import os, sys, argparse, warnings
import cv2
import numpy as np
import torch
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib import font_manager

# Suppress non-critical MediaPipe warnings
warnings.filterwarnings('ignore', category=UserWarning)

# ── Import the existing explainability pipeline ──────────────────
from explainability import (
    run_explainability, _norm, _overlay,
    AVAILABLE_METHODS, METHOD_NAMES,
)

# ═══════════════════════════════════════════════════════════════
#  MediaPipe Face Mesh — Polygon-based Region Segmentation
# ═══════════════════════════════════════════════════════════════

# MediaPipe Face Mesh has 478 landmarks.
# We define each region as an ORDERED polygon boundary (counter-clockwise)
# using specific landmark indices. This produces clean, non-overlapping masks.
# Reference: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png

# ── ORDERED polygon boundaries for each facial region ──
# Each list is a closed boundary path (first point connects back to last)

REGION_POLYGONS = {
    'Left Eye': [
        # Left eye + eyebrow region boundary (ordered clockwise)
        # Top: eyebrow, Bottom: eye lower lid
        70, 63, 105, 66, 107,   # left eyebrow top edge
        55, 65, 52, 53, 46,     # eyebrow inner end → wrap down
        225, 224, 223, 222, 221, # below eyebrow outer
        189, 190, 173,           # outer corner lower
        155, 154, 153, 145, 144, 163, 7, 33,  # eye lower contour
        246, 161, 160, 159, 158, 157,  # eye upper contour
    ],
    'Right Eye': [
        # Right eye + eyebrow (mirrored)
        300, 293, 334, 296, 336,
        285, 295, 282, 283, 276,
        445, 444, 443, 442, 441,
        413, 414, 398,
        384, 385, 386, 387, 388, 466, 263, 249,
        390, 373, 374, 380, 381, 382,
    ],
    'Nose': [
        # Nose: from bridge between eyes down to nose tip and wings
        # Ordered boundary around the nose
        168, 6, 197, 195, 5,     # nose bridge (top to bottom)
        48, 115, 131,             # left nostril wing
        134, 51, 3,               # left nose base
        196, 174, 217,            # around left alar
        198, 236, 3, 51, 45,      # left side → tip
        1, 19, 94, 2,             # nose tip bottom
        275, 281, 248, 456, 419,  # right side
        399, 437, 355,            # right alar
        278, 344, 440,            # right nostril wing
    ],
    'Mouth': [
        # Mouth region — area around lips including nasolabial folds
        # Boundary from upper lip corners to chin crease
        61, 185, 40, 39, 37,             # left lip corner → upper left
        0,                               # upper lip center top
        267, 269, 270, 409, 291,        # upper right → right lip corner
        375, 321, 405, 314,             # right lower lip
        17, 84, 181, 91, 146,           # lower lip → left
    ],
    'Forehead': [
        # Forehead: above eyebrows, below hairline
        # Goes along top of face oval, then across eyebrow tops
        10, 338, 297, 332, 284, 251,    # top of head right side
        389, 356,                        # right temple
        264, 447, 366, 401, 435, 288,   # right face oval upper
        336, 296, 334, 293, 300,         # right eyebrow top (right to left)
        283, 282, 295, 285,              # right eyebrow inner
        8,                               # glabella center
        55, 107, 66, 105, 63, 70,       # left eyebrow top (right to left)
        46, 53, 52, 65,                  # left eyebrow inner
        162, 127, 234, 93, 132,         # left face oval upper
        58, 172, 136, 150,               # left temple
        149, 176, 148, 152,              # left hairline
        21, 54, 103, 67, 109,           # top of head left side
    ],
    'Chin': [
        # Chin: below mouth, jawline lower portion
        # Boundary from lip bottom → jawline → chin bottom
        61, 146, 91, 181, 84,           # left lower lip
        17,                              # chin center (below lip)
        314, 405, 321, 375, 291,        # right lower lip
        409, 270, 269, 267,             # right lower mouth area
        321, 314, 17, 84, 181, 91,      # actual lower lip line
        # Jawline
        397, 365, 379, 378, 400, 377,   # right jaw
        152, 148, 176, 149, 150,         # chin bottom center
        136, 172, 58, 132,              # left jaw
    ],
    'Left Cheek': [
        # Left cheek: between left eye, nose, mouth, and jawline
        # Ordered boundary
        93, 132, 58, 172, 136, 150, 149, 176, 148, 152,  # jawline left
        377, 400, 378, 379,             # (skip - that's right side)
        # Actually just left side:
        234, 127, 162, 21,               # upper left face boundary
        54, 103, 67, 109, 10,           # (too high, let's stay lower)
        # Simplified left cheek boundary:
        116, 117, 118, 119, 120,         # left cheek contour
        100, 142, 36, 205, 187, 123,    # cheek center
        50, 101, 48,                     # near nose
        131, 198, 217, 174, 196,         # nose side
        3, 51, 45, 44, 125, 143,         # lower cheek boundary
        35, 226, 31, 228,               # jaw connection
    ],
    'Right Cheek': [
        # Right cheek: mirror of left
        345, 346, 347, 348, 349,
        329, 371, 266, 425, 411, 352,
        280, 330, 278,
        355, 399, 437, 420, 419,
        248, 281, 275, 274, 354, 372,
        265, 446, 261, 448,
    ],
}

# Also keep a simpler definition for the region names list
REGION_NAMES = list(REGION_POLYGONS.keys())

# Colors for each region (RGB, 0–1 scale)
REGION_COLORS = {
    'Left Eye':    (0.267, 0.667, 0.933),   # sky blue
    'Right Eye':   (0.267, 0.667, 0.933),   # sky blue (same for symmetry)
    'Nose':        (0.933, 0.733, 0.267),   # golden
    'Mouth':       (0.933, 0.267, 0.267),   # red
    'Forehead':    (0.600, 0.400, 0.800),   # purple
    'Chin':        (0.267, 0.800, 0.467),   # green
    'Left Cheek':  (1.000, 0.600, 0.400),   # peach
    'Right Cheek': (1.000, 0.600, 0.400),   # peach (same for symmetry)
}

# Bar chart colors (hex) — premium palette
BAR_COLORS = {
    'Left Eye':    '#44AAEE',
    'Right Eye':   '#2288CC',
    'Nose':        '#EEBB44',
    'Mouth':       '#EE4444',
    'Forehead':    '#9966CC',
    'Chin':        '#44CC77',
    'Left Cheek':  '#FF9966',
    'Right Cheek': '#DD7744',
}


# ═══════════════════════════════════════════════════════════════
#  Face Mesh Detection
# ═══════════════════════════════════════════════════════════════

_FACE_LANDMARKER = None
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face_landmarker.task')


def _get_landmarker():
    """Lazy-load the MediaPipe FaceLandmarker."""
    global _FACE_LANDMARKER
    if _FACE_LANDMARKER is not None:
        return _FACE_LANDMARKER

    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions

    if not os.path.exists(_MODEL_PATH):
        print(f"[INFO] Downloading MediaPipe Face Landmarker model...")
        import urllib.request
        url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
        urllib.request.urlretrieve(url, _MODEL_PATH)
        print(f"[INFO] Downloaded to {_MODEL_PATH}")

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_MODEL_PATH),
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    _FACE_LANDMARKER = vision.FaceLandmarker.create_from_options(options)
    return _FACE_LANDMARKER


def detect_landmarks(pil_image):
    """
    Detect 478 face mesh landmarks on a PIL Image.
    Returns: numpy array of shape (478, 2) with (x, y) in pixel coords,
             or None if no face detected.
    """
    import mediapipe as mp

    landmarker = _get_landmarker()
    img_np = np.array(pil_image)
    h, w = img_np.shape[:2]

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=img_np
    )
    result = landmarker.detect(mp_image)

    if not result.face_landmarks or len(result.face_landmarks) == 0:
        return None

    landmarks = result.face_landmarks[0]
    coords = np.array([[lm.x * w, lm.y * h] for lm in landmarks])
    return coords


# ═══════════════════════════════════════════════════════════════
#  Region Mask Generation — Coordinate-based approach
# ═══════════════════════════════════════════════════════════════

def create_region_masks(landmarks, img_shape, attr_shape=(14, 14)):
    """
    Given face landmarks, create region masks using coordinate-based
    spatial partitioning. This is more robust than polygon indices because
    it adapts to the actual face geometry detected.

    Regions are defined by their anatomical position relative to key
    anchor landmarks (eye centers, nose tip, mouth center, jawline).
    """
    h, w = img_shape[:2]
    attr_h, attr_w = attr_shape

    # ── Key anchor points ──
    # Left eye center (average of eye contour)
    left_eye_pts = landmarks[[33, 133, 159, 145, 160, 144, 161, 163, 7, 246]]
    left_eye_center = left_eye_pts.mean(axis=0)

    # Right eye center
    right_eye_pts = landmarks[[362, 263, 386, 374, 385, 373, 384, 390, 249, 466]]
    right_eye_center = right_eye_pts.mean(axis=0)

    # Left eyebrow top
    left_brow_top = landmarks[[70, 63, 105, 66, 107]].mean(axis=0)

    # Right eyebrow top
    right_brow_top = landmarks[[300, 293, 334, 296, 336]].mean(axis=0)

    # Nose tip
    nose_tip = landmarks[1]

    # Nose bridge top
    nose_bridge_top = landmarks[168]

    # Mouth center
    mouth_top = landmarks[0]     # upper lip center
    mouth_bottom = landmarks[17] # lower lip center
    mouth_center = (mouth_top + mouth_bottom) / 2

    # Mouth corners
    mouth_left = landmarks[61]
    mouth_right = landmarks[291]

    # Chin bottom
    chin_bottom = landmarks[152]

    # Face oval key points for boundary
    face_left = landmarks[234]   # leftmost face point
    face_right = landmarks[454]  # rightmost face point

    # Jawline points
    jaw_left = landmarks[172]
    jaw_right = landmarks[397]

    # ── Build coordinate-based region masks ──
    # Create meshgrid for the full image
    yy, xx = np.mgrid[0:h, 0:w]

    # Key Y thresholds (relative to face geometry)
    brow_y = min(left_brow_top[1], right_brow_top[1])        # top of eyebrows
    eye_bottom_y = max(landmarks[145][1], landmarks[374][1])  # below eyes
    nose_bottom_y = landmarks[2][1]                            # bottom of nose
    mouth_top_y = mouth_top[1]                                 # top of mouth
    mouth_bottom_y = mouth_bottom[1]                           # bottom of mouth

    # Key X thresholds
    nose_left_x = landmarks[48][1]   # actually use x
    nose_left_x = landmarks[48][0]
    nose_right_x = landmarks[278][0]
    face_center_x = (face_left[0] + face_right[0]) / 2

    # Eye widths for boundary
    left_eye_outer_x = landmarks[33][0]
    left_eye_inner_x = landmarks[133][0]
    right_eye_inner_x = landmarks[362][0]
    right_eye_outer_x = landmarks[263][0]

    masks = {}
    vis_masks = {}

    # ── 1. FOREHEAD: above eyebrows ──
    forehead_mask = (yy < brow_y) & (yy > 0)
    # Constrain to face width (with some margin)
    face_width = face_right[0] - face_left[0]
    forehead_left = face_left[0] + face_width * 0.05
    forehead_right = face_right[0] - face_width * 0.05
    forehead_mask &= (xx > forehead_left) & (xx < forehead_right)

    # ── 2. LEFT EYE: eye + eyebrow region ──
    left_eye_mask = (
        (yy >= brow_y - (eye_bottom_y - brow_y) * 0.3) &
        (yy <= eye_bottom_y) &
        (xx >= left_eye_outer_x - 10) &
        (xx <= left_eye_inner_x + 10)
    )

    # ── 3. RIGHT EYE: eye + eyebrow region ──
    right_eye_mask = (
        (yy >= brow_y - (eye_bottom_y - brow_y) * 0.3) &
        (yy <= eye_bottom_y) &
        (xx >= right_eye_inner_x - 10) &
        (xx <= right_eye_outer_x + 10)
    )

    # ── 4. NOSE: between eyes down to nose bottom ──
    nose_mask = (
        (yy >= nose_bridge_top[1]) &
        (yy <= nose_bottom_y + 5) &
        (xx >= nose_left_x - 8) &
        (xx <= nose_right_x + 8)
    )

    # ── 5. MOUTH: lips and immediate surround ──
    mouth_height = mouth_bottom_y - mouth_top_y
    mouth_width = mouth_right[0] - mouth_left[0]
    mouth_mask = (
        (yy >= mouth_top_y - mouth_height * 0.5) &
        (yy <= mouth_bottom_y + mouth_height * 0.5) &
        (xx >= mouth_left[0] - mouth_width * 0.15) &
        (xx <= mouth_right[0] + mouth_width * 0.15)
    )

    # ── 6. CHIN: below mouth to chin bottom ──
    chin_mask = (
        (yy > mouth_bottom_y + mouth_height * 0.3) &
        (yy <= chin_bottom[1] + 5) &
        (xx >= jaw_left[0]) &
        (xx <= jaw_right[0])
    )

    # ── 7. LEFT CHEEK: between eye, nose, mouth, and jawline ──
    left_cheek_mask = (
        (yy >= eye_bottom_y) &
        (yy <= mouth_bottom_y + mouth_height * 0.3) &
        (xx >= face_left[0]) &
        (xx < nose_left_x - 3)
    )

    # ── 8. RIGHT CHEEK: mirror of left ──
    right_cheek_mask = (
        (yy >= eye_bottom_y) &
        (yy <= mouth_bottom_y + mouth_height * 0.3) &
        (xx > nose_right_x + 3) &
        (xx <= face_right[0])
    )

    # Store raw masks
    raw_masks = {
        'Forehead': forehead_mask,
        'Left Eye': left_eye_mask,
        'Right Eye': right_eye_mask,
        'Nose': nose_mask,
        'Mouth': mouth_mask,
        'Chin': chin_mask,
        'Left Cheek': left_cheek_mask,
        'Right Cheek': right_cheek_mask,
    }

    # ── Remove overlaps with priority: Eyes > Nose > Mouth > Cheeks > Forehead > Chin ──
    priority = ['Left Eye', 'Right Eye', 'Nose', 'Mouth', 'Left Cheek', 'Right Cheek', 'Forehead', 'Chin']
    claimed = np.zeros((h, w), dtype=bool)

    for region in priority:
        m = raw_masks[region] & ~claimed
        vis_masks[region] = m
        # Downscale to attribution resolution
        attr_mask = cv2.resize(m.astype(np.uint8), (attr_w, attr_h),
                               interpolation=cv2.INTER_AREA)
        masks[region] = attr_mask > 0.2
        claimed |= m

    return masks, vis_masks


# ═══════════════════════════════════════════════════════════════
#  Attribution Quantification per Region
# ═══════════════════════════════════════════════════════════════

def quantify_region_attribution(attribution_map, region_masks):
    """
    Compute per-region attribution scores from a spatial attribution heatmap.

    Args:
        attribution_map: (H, W) numpy array — spatial attribution from explainability.
        region_masks:    dict {region_name: (H, W) bool mask}

    Returns:
        dict {region_name: {
            'raw_score': float,       # sum of attribution in region
            'mean_score': float,      # avg attribution per pixel in region
            'percentage': float,      # % of total face attribution in this region
            'area_percentage': float, # % of face area this region covers
            'density': float,         # attribution density (mean / overall_mean)
        }}
    """
    attr = _norm(attribution_map)  # normalize to [0, 1]
    total_attr = attr.sum() + 1e-8
    total_area = sum(m.sum() for m in region_masks.values()) + 1e-8
    overall_mean = attr.mean() + 1e-8

    results = {}
    for region_name, mask in region_masks.items():
        area = mask.sum()
        if area == 0:
            results[region_name] = {
                'raw_score': 0.0,
                'mean_score': 0.0,
                'percentage': 0.0,
                'area_percentage': 0.0,
                'density': 0.0,
            }
            continue

        region_attr = attr[mask]
        raw = float(region_attr.sum())
        mean = float(region_attr.mean())

        results[region_name] = {
            'raw_score': raw,
            'mean_score': mean,
            'percentage': raw / total_attr * 100,
            'area_percentage': area / total_area * 100,
            'density': mean / overall_mean,
        }

    return results


# ═══════════════════════════════════════════════════════════════
#  Full Pipeline
# ═══════════════════════════════════════════════════════════════

def run_facial_region_breakdown(video_path, model_key='c23', device=None,
                                 method='grad_att', out_dir='output/facial_regions'):
    """
    Complete pipeline:
    1. Run explainability to get attribution maps
    2. Detect face landmarks on each frame
    3. Segment into regions
    4. Quantify attribution per region
    5. Generate publication-quality visualizations
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Facial Region Attribution Breakdown")
    print(f"  Method: {METHOD_NAMES.get(method, method)}")
    print(f"{'='*60}")

    # ── 1. Run explainability ──
    print("\n[STEP 1/4] Running explainability analysis...")
    results = run_explainability(
        video_path, model_key, device,
        methods=[method],
        target='cls'
    )

    attribution = results['attributions'].get(method)
    if attribution is None:
        print(f"[ERROR] Method '{method}' did not produce attribution maps.")
        return None

    frames = results['frames']
    T = len(frames)
    prediction = results['prediction']
    confidence = results['confidence']

    print(f"\n[STEP 2/4] Detecting face landmarks with MediaPipe Face Mesh...")

    # ── 2. Detect landmarks & segment regions per frame ──
    per_frame_data = []
    for t in range(T):
        frame = frames[t]
        frame_np = np.array(frame)
        landmarks = detect_landmarks(frame)

        if landmarks is None:
            print(f"  [WARN] No face detected in frame {t+1} — using uniform mask")
            # Fallback: divide into a simple grid
            attr_h, attr_w = attribution[t].shape
            region_masks = {r: np.ones((attr_h, attr_w), dtype=bool) for r in REGION_NAMES}
            vis_masks = {r: np.ones(frame_np.shape[:2], dtype=bool) for r in REGION_NAMES}
        else:
            print(f"  ✓ Frame {t+1}: {len(landmarks)} landmarks detected")
            attr_shape = attribution[t].shape
            region_masks, vis_masks = create_region_masks(
                landmarks, frame_np.shape, attr_shape
            )

        # Quantify attribution per region
        region_scores = quantify_region_attribution(attribution[t], region_masks)

        per_frame_data.append({
            'frame_idx': t,
            'frame': frame_np,
            'landmarks': landmarks,
            'region_masks': region_masks,
            'vis_masks': vis_masks,
            'region_scores': region_scores,
            'attribution': attribution[t],
        })

    # ── 3. Aggregate across frames ──
    print(f"\n[STEP 3/4] Quantifying regional attribution...")
    avg_scores = {}
    for region_name in REGION_NAMES:
        vals = [fd['region_scores'][region_name] for fd in per_frame_data
                if region_name in fd['region_scores']]
        if vals:
            avg_scores[region_name] = {
                'raw_score': np.mean([v['raw_score'] for v in vals]),
                'mean_score': np.mean([v['mean_score'] for v in vals]),
                'percentage': np.mean([v['percentage'] for v in vals]),
                'area_percentage': np.mean([v['area_percentage'] for v in vals]),
                'density': np.mean([v['density'] for v in vals]),
            }

    # Print summary table
    print(f"\n  {'Region':<15} {'Attribution %':>15} {'Density':>10} {'Area %':>10}")
    print(f"  {'─'*15} {'─'*15} {'─'*10} {'─'*10}")
    sorted_regions = sorted(avg_scores.items(), key=lambda x: x[1]['percentage'], reverse=True)
    for name, s in sorted_regions:
        print(f"  {name:<15} {s['percentage']:>14.1f}% {s['density']:>9.2f}x {s['area_percentage']:>9.1f}%")

    # ── 4. Generate visualizations ──
    print(f"\n[STEP 4/4] Generating visualizations...")

    saved = []
    saved.append(_save_headline_bar_chart(avg_scores, prediction, confidence, method, out_dir))
    saved.append(_save_per_frame_bar_charts(per_frame_data, prediction, confidence, method, out_dir))
    saved.append(_save_annotated_faces(per_frame_data, prediction, confidence, method, out_dir))
    saved.append(_save_combined_figure(per_frame_data, avg_scores, prediction, confidence, method, out_dir))
    saved.append(_save_density_chart(avg_scores, prediction, confidence, method, out_dir))

    print(f"\n{'='*60}")
    print(f"  Done! {len(saved)} visualizations → {out_dir}/")
    for p in saved:
        print(f"    → {os.path.basename(p)}")
    print(f"{'='*60}\n")

    return {
        'per_frame_data': per_frame_data,
        'avg_scores': avg_scores,
        'prediction': prediction,
        'confidence': confidence,
        'method': method,
        'saved_files': saved,
    }


# ═══════════════════════════════════════════════════════════════
#  Visualization Functions
# ═══════════════════════════════════════════════════════════════

def _setup_style():
    """Set up matplotlib style for premium-looking charts."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.facecolor': '#0D1117',
        'axes.facecolor': '#161B22',
        'axes.edgecolor': '#30363D',
        'text.color': '#E6EDF3',
        'axes.labelcolor': '#E6EDF3',
        'xtick.color': '#8B949E',
        'ytick.color': '#8B949E',
        'grid.color': '#21262D',
        'grid.alpha': 0.6,
    })


def _save_headline_bar_chart(avg_scores, prediction, confidence, method, out_dir):
    """Save the headline bar chart — averaged attribution per facial region."""
    _setup_style()

    regions = list(avg_scores.keys())
    percentages = [avg_scores[r]['percentage'] for r in regions]
    colors = [BAR_COLORS.get(r, '#888888') for r in regions]

    # Sort by percentage descending
    sorted_data = sorted(zip(regions, percentages, colors), key=lambda x: x[1], reverse=True)
    regions, percentages, colors = zip(*sorted_data)

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.barh(range(len(regions)), percentages, color=colors,
                   edgecolor='#30363D', linewidth=0.8, height=0.65, zorder=3)

    # Add value labels
    for i, (bar, pct) in enumerate(zip(bars, percentages)):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{pct:.1f}%', va='center', ha='left', fontsize=12,
                fontweight='bold', color='#E6EDF3')

    ax.set_yticks(range(len(regions)))
    ax.set_yticklabels(regions, fontsize=13, fontweight='600')
    ax.invert_yaxis()
    ax.set_xlabel('Attribution Share (%)', fontsize=13, fontweight='600')
    ax.set_xlim(0, max(percentages) * 1.25)
    ax.grid(axis='x', alpha=0.3, linestyle='--', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    verdict_color = '#F85149' if prediction == 'FAKE' else '#3FB950'
    title = (f"Facial Region Attribution — {METHOD_NAMES.get(method, method)}\n"
             f"{prediction} ({confidence * 100:.1f}%) • Average across {4} frames")
    ax.set_title(title, fontsize=15, fontweight='bold', color=verdict_color, pad=15)

    plt.tight_layout()
    path = os.path.join(out_dir, 'region_attribution_headline.png')
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {path}")
    return path


def _save_per_frame_bar_charts(per_frame_data, prediction, confidence, method, out_dir):
    """Save per-frame bar charts side by side."""
    _setup_style()

    T = len(per_frame_data)
    fig, axes = plt.subplots(1, T, figsize=(5 * T, 6), sharey=True)
    if T == 1:
        axes = [axes]

    for t, (ax, fd) in enumerate(zip(axes, per_frame_data)):
        scores = fd['region_scores']
        regions = list(scores.keys())
        percentages = [scores[r]['percentage'] for r in regions]
        colors = [BAR_COLORS.get(r, '#888888') for r in regions]

        sorted_data = sorted(zip(regions, percentages, colors), key=lambda x: x[1], reverse=True)
        regions_s, pcts_s, colors_s = zip(*sorted_data)

        bars = ax.barh(range(len(regions_s)), pcts_s, color=colors_s,
                       edgecolor='#30363D', linewidth=0.5, height=0.6, zorder=3)

        for bar, pct in zip(bars, pcts_s):
            if pct > 1:
                ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                        f'{pct:.1f}%', va='center', ha='left', fontsize=9,
                        fontweight='bold', color='#C9D1D9')

        ax.set_yticks(range(len(regions_s)))
        if t == 0:
            ax.set_yticklabels(regions_s, fontsize=10, fontweight='500')
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlabel('Attribution %', fontsize=10)
        ax.set_title(f'Frame {t + 1}', fontsize=13, fontweight='bold', color='#58A6FF')
        ax.grid(axis='x', alpha=0.2, linestyle='--', zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    verdict_color = '#F85149' if prediction == 'FAKE' else '#3FB950'
    fig.suptitle(
        f"Per-Frame Facial Region Attribution — {METHOD_NAMES.get(method, method)}\n"
        f"{prediction} ({confidence * 100:.1f}%)",
        fontsize=15, fontweight='bold', color=verdict_color, y=1.02
    )
    plt.tight_layout()
    path = os.path.join(out_dir, 'region_attribution_per_frame.png')
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {path}")
    return path


def _save_annotated_faces(per_frame_data, prediction, confidence, method, out_dir):
    """Save face images with region masks overlaid + attribution heatmap."""
    _setup_style()

    T = len(per_frame_data)
    fig, axes = plt.subplots(3, T, figsize=(5 * T, 15))
    if T == 1:
        axes = axes.reshape(3, 1)

    for t in range(T):
        fd = per_frame_data[t]
        frame = fd['frame'].copy()
        attr = fd['attribution']
        h, w = frame.shape[:2]

        # Row 0: Original face
        axes[0, t].imshow(frame)
        axes[0, t].set_title(f'Frame {t+1}', fontsize=13, fontweight='bold', color='#58A6FF')
        axes[0, t].axis('off')

        # Row 1: Attribution heatmap overlay
        ov, _, _ = _overlay(frame, attr, alpha=0.5)
        axes[1, t].imshow(ov)
        axes[1, t].set_title(f'Attribution Heatmap', fontsize=12, color='#C9D1D9')
        axes[1, t].axis('off')

        # Row 2: Region segmentation overlay
        region_viz = frame.copy().astype(np.float32) / 255.0
        for region_name, vis_mask in fd['vis_masks'].items():
            if region_name not in REGION_COLORS or vis_mask.sum() == 0:
                continue
            color = REGION_COLORS[region_name]
            # Resize mask to match frame if needed
            if vis_mask.shape != (h, w):
                vis_mask = cv2.resize(vis_mask.astype(np.uint8), (w, h),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
            for c in range(3):
                region_viz[:, :, c] = np.where(
                    vis_mask,
                    region_viz[:, :, c] * 0.5 + color[c] * 0.5,
                    region_viz[:, :, c]
                )
            # Draw contour
            contours, _ = cv2.findContours(
                vis_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            region_viz_uint8 = (region_viz * 255).astype(np.uint8)
            cv2.drawContours(region_viz_uint8, contours, -1,
                             tuple(int(c * 255) for c in color), 2)
            region_viz = region_viz_uint8.astype(np.float32) / 255.0

        axes[2, t].imshow((region_viz * 255).astype(np.uint8))
        axes[2, t].set_title(f'Region Segmentation', fontsize=12, color='#C9D1D9')
        axes[2, t].axis('off')

    # Add legend
    legend_patches = [
        mpatches.Patch(
            facecolor=REGION_COLORS[r],
            edgecolor='white',
            label=r
        )
        for r in REGION_NAMES if r in REGION_COLORS
    ]
    fig.legend(handles=legend_patches, loc='lower center', ncol=4,
               fontsize=10, framealpha=0.8,
               facecolor='#161B22', edgecolor='#30363D',
               labelcolor='#E6EDF3')

    verdict_color = '#F85149' if prediction == 'FAKE' else '#3FB950'
    fig.suptitle(
        f"Facial Region Segmentation — {METHOD_NAMES.get(method, method)}\n"
        f"{prediction} ({confidence * 100:.1f}%)",
        fontsize=16, fontweight='bold', color=verdict_color, y=0.98
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    path = os.path.join(out_dir, 'region_segmentation_annotated.png')
    fig.savefig(path, dpi=160, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {path}")
    return path


def _save_density_chart(avg_scores, prediction, confidence, method, out_dir):
    """Save a density (normalized attribution) chart — how concentrated is attention in each region."""
    _setup_style()

    regions = list(avg_scores.keys())
    densities = [avg_scores[r]['density'] for r in regions]
    area_pcts = [avg_scores[r]['area_percentage'] for r in regions]
    attr_pcts = [avg_scores[r]['percentage'] for r in regions]
    colors = [BAR_COLORS.get(r, '#888888') for r in regions]

    # Sort by density descending
    sorted_data = sorted(zip(regions, densities, attr_pcts, area_pcts, colors),
                         key=lambda x: x[1], reverse=True)
    regions, densities, attr_pcts, area_pcts, colors = zip(*sorted_data)

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(regions))
    width = 0.35

    bars1 = ax.bar(x - width/2, attr_pcts, width, label='Attribution %',
                   color=colors, edgecolor='#30363D', linewidth=0.8, zorder=3)
    bars2 = ax.bar(x + width/2, area_pcts, width, label='Area %',
                   color=[c + '55' for c in colors],  # transparent version
                   edgecolor='#30363D', linewidth=0.8, zorder=3, alpha=0.5)

    # Density annotation
    for i, (d, ap) in enumerate(zip(densities, attr_pcts)):
        ax.annotate(f'{d:.1f}×',
                    xy=(x[i] - width/2, ap),
                    xytext=(0, 8), textcoords='offset points',
                    ha='center', va='bottom',
                    fontsize=10, fontweight='bold',
                    color='#F0E68C' if d > 1.5 else '#8B949E')

    ax.set_xticks(x)
    ax.set_xticklabels(regions, fontsize=11, fontweight='500', rotation=25, ha='right')
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='600')
    ax.legend(fontsize=11, facecolor='#161B22', edgecolor='#30363D',
              labelcolor='#E6EDF3', loc='upper right')
    ax.grid(axis='y', alpha=0.2, linestyle='--', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    verdict_color = '#F85149' if prediction == 'FAKE' else '#3FB950'
    ax.set_title(
        f"Attribution Density — Area vs. Attention\n"
        f"{prediction} ({confidence * 100:.1f}%) • Annotations show density = Attribution/Area ratio",
        fontsize=14, fontweight='bold', color=verdict_color, pad=15
    )

    plt.tight_layout()
    path = os.path.join(out_dir, 'region_density_analysis.png')
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {path}")
    return path


def _save_combined_figure(per_frame_data, avg_scores, prediction, confidence, method, out_dir):
    """
    Combined publication-quality figure:
    Left: Frame with attribution overlay + region boundaries
    Right: Headline bar chart
    """
    _setup_style()

    T = len(per_frame_data)
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.3], hspace=0.35, wspace=0.25)

    # ── Top Left: Best frame with attribution + region overlay ──
    ax_face = fig.add_subplot(gs[0, 0])
    # Use first frame (or the one with most detected landmarks)
    best_idx = 0
    for i, fd in enumerate(per_frame_data):
        if fd['landmarks'] is not None:
            best_idx = i
            break

    fd = per_frame_data[best_idx]
    frame = fd['frame'].copy()
    attr = fd['attribution']
    h, w = frame.shape[:2]

    # Create attribution overlay with region contours
    ov, _, a_norm = _overlay(frame, attr, alpha=0.45)

    # Draw region contours on the overlay
    for region_name, vis_mask in fd['vis_masks'].items():
        if region_name not in REGION_COLORS or vis_mask.sum() == 0:
            continue
        if vis_mask.shape != (h, w):
            vis_mask = cv2.resize(vis_mask.astype(np.uint8), (w, h),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
        contours, _ = cv2.findContours(
            vis_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        color_rgb = tuple(int(c * 255) for c in REGION_COLORS[region_name])
        cv2.drawContours(ov, contours, -1, color_rgb, 2)

    ax_face.imshow(ov)
    ax_face.set_title(f'Frame {best_idx + 1} — Attribution + Regions',
                      fontsize=13, fontweight='bold', color='#58A6FF')
    ax_face.axis('off')

    # ── Bottom Left: Region segmentation ──
    ax_seg = fig.add_subplot(gs[1, 0])
    region_viz = frame.copy().astype(np.float32) / 255.0
    for region_name, vis_mask in fd['vis_masks'].items():
        if region_name not in REGION_COLORS or vis_mask.sum() == 0:
            continue
        color = REGION_COLORS[region_name]
        if vis_mask.shape != (h, w):
            vis_mask = cv2.resize(vis_mask.astype(np.uint8), (w, h),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
        for c in range(3):
            region_viz[:, :, c] = np.where(
                vis_mask,
                region_viz[:, :, c] * 0.4 + color[c] * 0.6,
                region_viz[:, :, c] * 0.3
            )
    ax_seg.imshow((region_viz * 255).astype(np.uint8))
    ax_seg.set_title('Region Segmentation', fontsize=13, fontweight='bold', color='#58A6FF')
    ax_seg.axis('off')

    # Legend under segmentation
    legend_patches = [
        mpatches.Patch(facecolor=REGION_COLORS[r], edgecolor='white', label=r, linewidth=0.8)
        for r in REGION_NAMES if r in REGION_COLORS
    ]
    ax_seg.legend(handles=legend_patches, loc='lower center',
                  ncol=4, fontsize=8, framealpha=0.85,
                  facecolor='#161B22', edgecolor='#30363D',
                  labelcolor='#E6EDF3',
                  bbox_to_anchor=(0.5, -0.12))

    # ── Right: Headline bar chart spanning both rows ──
    ax_bar = fig.add_subplot(gs[:, 1])

    regions = list(avg_scores.keys())
    percentages = [avg_scores[r]['percentage'] for r in regions]
    densities = [avg_scores[r]['density'] for r in regions]
    colors = [BAR_COLORS.get(r, '#888888') for r in regions]

    sorted_data = sorted(zip(regions, percentages, densities, colors),
                         key=lambda x: x[1], reverse=True)
    regions, percentages, densities, colors = zip(*sorted_data)

    bars = ax_bar.barh(range(len(regions)), percentages, color=colors,
                       edgecolor='#30363D', linewidth=0.8, height=0.6, zorder=3)

    for i, (bar, pct, den) in enumerate(zip(bars, percentages, densities)):
        # Attribution percentage
        ax_bar.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f'{pct:.1f}%  ({den:.1f}× density)',
                    va='center', ha='left', fontsize=11,
                    fontweight='bold', color='#E6EDF3')

    ax_bar.set_yticks(range(len(regions)))
    ax_bar.set_yticklabels(regions, fontsize=13, fontweight='600')
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel('Attribution Share (%)', fontsize=12, fontweight='600')
    ax_bar.set_xlim(0, max(percentages) * 1.5)
    ax_bar.grid(axis='x', alpha=0.2, linestyle='--', zorder=0)
    ax_bar.spines['top'].set_visible(False)
    ax_bar.spines['right'].set_visible(False)
    ax_bar.set_title('Regional Attribution Breakdown',
                     fontsize=14, fontweight='bold', color='#58A6FF', pad=12)

    # Overall title
    verdict_color = '#F85149' if prediction == 'FAKE' else '#3FB950'
    fig.suptitle(
        f"FakeSTormer — Facial Region Attribution Analysis\n"
        f"{prediction} ({confidence * 100:.1f}%) • {METHOD_NAMES.get(method, method)}",
        fontsize=17, fontweight='bold', color=verdict_color, y=0.99
    )

    path = os.path.join(out_dir, 'region_combined_analysis.png')
    fig.savefig(path, dpi=160, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {path}")
    return path


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description='FakeSTormer — Facial Region Attribution Breakdown')
    p.add_argument('--video', '-v', required=True, help='Path to video file')
    p.add_argument('--model', '-m', default='c23', choices=['c0', 'c23'],
                   help='Model variant (default: c23)')
    p.add_argument('--method', default='grad_att',
                   choices=AVAILABLE_METHODS,
                   help=f'Attribution method (default: grad_att)')
    p.add_argument('--device', '-d', default=None,
                   help='Device (default: auto)')
    p.add_argument('--output_dir', '-o', default='output/facial_regions',
                   help='Output directory (default: output/facial_regions)')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.video):
        print(f"[ERROR] Video not found: {args.video}")
        sys.exit(1)

    result = run_facial_region_breakdown(
        args.video,
        model_key=args.model,
        device=args.device,
        method=args.method,
        out_dir=args.output_dir,
    )

    if result is None:
        sys.exit(1)


if __name__ == '__main__':
    main()
