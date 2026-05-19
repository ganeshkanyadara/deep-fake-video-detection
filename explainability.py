#!/usr/bin/env python3
"""
FakeSTormer — Advanced Transformer Explainability
==================================================
Generates per-frame spatial attribution maps using techniques adapted
from CNN-based GradCAM/GradCAM++ for Vision Transformers.

Techniques:
  1. Gradient × Attention  (Chefer et al., 2021) — gold standard for ViT
  2. Attention Rollout      (Abnar & Zuidema, 2020) — pure attention flow
  3. Gradient-weighted Rollout                      — hybrid approach
  4. Last-Layer Attention                           — simple baseline
  5. Input × Gradient Saliency                      — classic gradient saliency

Usage:
    python explainability.py --video path/to/video.mp4
    python explainability.py --video path/to/video.mp4 --method grad_att
    python explainability.py --video path/to/video.mp4 --method all --model c0
"""

import os, sys, argparse, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from einops import rearrange
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from inference import (
    build_and_load, extract_frames, crop_faces, preprocess_frames,
    TopDownDetector, TimeViT, Block2D, Attention, PROJECT_ROOT,
    _single_forward,
)

AVAILABLE_METHODS = ['grad_att', 'rollout', 'grad_rollout', 'last_layer', 'input_grad']
METHOD_NAMES = {
    'grad_att':      'Gradient × Attention',
    'rollout':       'Attention Rollout',
    'grad_rollout':  'Grad-weighted Rollout',
    'last_layer':    'Last-Layer Attention',
    'input_grad':    'Input × Gradient',
}

# ═══════════════════════════════════════════════════════════════
#  Attention Hooking
# ═══════════════════════════════════════════════════════════════

class AttentionStore:
    """Hooks into all Attention modules to capture weights & gradients."""

    def __init__(self, model):
        self.model = model
        self.spatial_attn = {}
        self.spatial_grad = {}
        self.temporal_attn = {}
        self.temporal_grad = {}
        self._originals = {}
        self._hooked = False

    def hook(self):
        if self._hooked:
            return
        for idx, blk in enumerate(self.model.backbone.blocks):
            self._patch(blk.attn, idx, self.spatial_attn, self.spatial_grad, f"s{idx}")
            if hasattr(blk, 'temporal_attn'):
                self._patch(blk.temporal_attn, idx, self.temporal_attn, self.temporal_grad, f"t{idx}")
        self._hooked = True

    def _patch(self, mod, idx, a_store, g_store, key):
        orig = mod.forward
        self._originals[key] = (mod, orig)

        def fwd(x, b_size=None, _mod=mod, _idx=idx, **_kw):
            B, N, C = x.shape
            qkv = _mod.qkv(x).reshape(B, N, 3, _mod.num_heads, C // _mod.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = (q * _mod.scale) @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            # Store a detached copy for later use
            a_store[_idx] = attn.detach().clone()
            # Register gradient hook if gradients are flowing
            if attn.requires_grad:
                attn.register_hook(lambda g, i=_idx: g_store.update({i: g.detach().clone()}))
            attn = _mod.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
            return _mod.proj_drop(_mod.proj(x))

        mod.forward = fwd

    def restore(self):
        for key, (mod, orig) in self._originals.items():
            mod.forward = orig
        self._originals.clear()
        self._hooked = False

    def clear(self):
        self.spatial_attn.clear(); self.spatial_grad.clear()
        self.temporal_attn.clear(); self.temporal_grad.clear()

# ═══════════════════════════════════════════════════════════════
#  Attribution Methods
# ═══════════════════════════════════════════════════════════════

def _to_spatial(attr_cls_row, B, T, H=14, W=14):
    return attr_cls_row.reshape(B * T, H, W).reshape(B, T, H, W)


def compute_grad_attention(store, B, T, H=14, W=14):
    """Chefer et al. 2021 — Gradient × Attention with rollout."""
    num_layers = len(store.spatial_attn)
    N = H * W + 1
    dev = store.spatial_attn[0].device
    R = torch.eye(N, device=dev).unsqueeze(0).expand(B * T, -1, -1).clone()
    for li in range(num_layers):
        attn = store.spatial_attn[li]
        if li in store.spatial_grad:
            cam = (store.spatial_grad[li] * attn).clamp(min=0).mean(dim=1)
        else:
            cam = attn.mean(dim=1)
        cam = cam + torch.eye(N, device=dev).unsqueeze(0)
        cam = cam / cam.sum(dim=-1, keepdim=True)
        R = cam @ R
    return _to_spatial(R[:, 0, 1:], B, T, H, W)


def compute_attention_rollout(store, B, T, H=14, W=14):
    """Abnar & Zuidema 2020 — pure attention rollout."""
    num_layers = len(store.spatial_attn)
    N = H * W + 1
    dev = store.spatial_attn[0].device
    R = torch.eye(N, device=dev).unsqueeze(0).expand(B * T, -1, -1).clone()
    I = torch.eye(N, device=dev).unsqueeze(0)
    for li in range(num_layers):
        a = store.spatial_attn[li].mean(dim=1)
        a = 0.5 * a + 0.5 * I
        a = a / a.sum(dim=-1, keepdim=True)
        R = a @ R
    return _to_spatial(R[:, 0, 1:], B, T, H, W)


def compute_grad_rollout(store, B, T, H=14, W=14):
    """Gradient-weighted attention rollout."""
    num_layers = len(store.spatial_attn)
    N = H * W + 1
    dev = store.spatial_attn[0].device
    R = torch.eye(N, device=dev).unsqueeze(0).expand(B * T, -1, -1).clone()
    I = torch.eye(N, device=dev).unsqueeze(0)
    for li in range(num_layers):
        attn = store.spatial_attn[li]
        if li in store.spatial_grad:
            w = store.spatial_grad[li].abs().mean(dim=(2, 3))
            w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
            a = (attn * w.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        else:
            a = attn.mean(dim=1)
        a = 0.5 * a + 0.5 * I
        a = a / a.sum(dim=-1, keepdim=True)
        R = a @ R
    return _to_spatial(R[:, 0, 1:], B, T, H, W)


def compute_last_layer_attention(store, B, T, H=14, W=14):
    """Raw CLS→patch attention from final transformer block."""
    last = max(store.spatial_attn.keys())
    attn = store.spatial_attn[last]
    return _to_spatial(attn[:, :, 0, 1:].mean(dim=1), B, T, H, W)


def compute_temporal_importance(store, B, T):
    """Per-frame importance from temporal attention layers."""
    if not store.temporal_attn:
        return None
    vals = []
    for li in sorted(store.temporal_attn.keys()):
        a = store.temporal_attn[li]          # (B*H*W, heads, T+1, T+1)
        v = a[:, :, -1, :-1].mean(dim=1)    # (B*H*W, T)
        vals.append(v.mean(dim=0))           # (T,)
    return torch.stack(vals).mean(dim=0).cpu().numpy()


def compute_temporal_artifact_maps(store, B, T, H=14, W=14):
    """
    Temporal Gradient × Attention — per-frame spatial maps of temporal artifacts.

    For each spatial patch position (14×14), computes how much the model's
    temporal attention (cross-frame relationships) at that location contributes
    to the FAKE decision. High values = temporal inconsistencies detected.

    Returns: (T, H, W) numpy array — per-frame temporal artifact heatmaps.
    """
    if not store.temporal_attn or not store.temporal_grad:
        return None

    artifact_maps = torch.zeros(T, H, W)
    count = 0

    for li in sorted(store.temporal_attn.keys()):
        if li not in store.temporal_grad:
            continue
        attn = store.temporal_attn[li]     # (B*H*W, heads, T+1, T+1)
        grad = store.temporal_grad[li]     # same shape

        # Gradient × Attention, positive only, mean over heads
        cam = (grad * attn).clamp(min=0).mean(dim=1)  # (B*H*W, T+1, T+1)

        # Frame-to-frame only (exclude temporal CLS token at index T)
        frame_cam = cam[:, :T, :T]  # (B*H*W, T, T)

        # For each frame: its cross-frame attention at each spatial position
        for t in range(T):
            # Attention FROM frame t TO other frames (exclude self-attention)
            mask = torch.ones(T, dtype=torch.bool)
            mask[t] = False
            cross = frame_cam[:, t, mask].sum(dim=-1)  # (B*H*W,)
            artifact_maps[t] += cross.reshape(H, W).cpu()

        count += 1

    if count > 0:
        artifact_maps /= count
    return artifact_maps.numpy()


def compute_frame_pair_matrix(store, B, T):
    """
    Frame-pair attention matrix showing temporal relationships.

    Returns: (T, T) numpy array — how strongly each pair of frames
    attends to each other (weighted by gradient if available).
    """
    if not store.temporal_attn:
        return None

    pair_matrix = torch.zeros(T, T)
    count = 0

    for li in sorted(store.temporal_attn.keys()):
        attn = store.temporal_attn[li]  # (B*H*W, heads, T+1, T+1)
        if li in store.temporal_grad:
            grad = store.temporal_grad[li]
            cam = (grad * attn).clamp(min=0).mean(dim=1)  # (B*H*W, T+1, T+1)
        else:
            cam = attn.mean(dim=1)

        # Frame-to-frame (exclude temporal CLS)
        frame_cam = cam[:, :T, :T]  # (B*H*W, T, T)
        pair_matrix += frame_cam.mean(dim=0).cpu()  # (T, T)
        count += 1

    if count > 0:
        pair_matrix /= count
    return pair_matrix.numpy()


def compute_temporal_diff_saliency(model, inp, target='cls'):
    """
    Temporal Difference Saliency — highlights which inter-frame pixel
    changes are most important for the FAKE decision.

    For consecutive frame pairs, computes (frame_diff × gradient) to show
    which spatial changes between frames the model treats as suspicious.

    Returns: list of (T-1) numpy arrays of shape (H, W) — one per frame pair.
    """
    inp_c = inp.clone().detach().requires_grad_(True)
    model.zero_grad()

    with torch.enable_grad():
        outs = model(inp_c)
        out = outs[0] if isinstance(outs, list) else outs
        score = out['cls'].squeeze() if target == 'cls' else out['hm'].sum()
        score.backward()

    grad = inp_c.grad.detach()   # (1, 3, T, H, W)
    T = inp.shape[2]

    diff_saliency = []
    for t in range(T - 1):
        # Pixel difference between consecutive frames
        diff = (inp_c.detach()[:, :, t+1] - inp_c.detach()[:, :, t])  # (1, 3, H, W)
        # Average gradient for both frames
        avg_grad = (grad[:, :, t] + grad[:, :, t+1]) / 2.0
        sal = (diff * avg_grad).abs().sum(dim=1)  # (1, H, W)
        diff_saliency.append(sal[0].cpu().numpy())

    return diff_saliency

# ═══════════════════════════════════════════════════════════════
#  Pipeline
# ═══════════════════════════════════════════════════════════════

def run_explainability(video_path, model_key='c23', device=None,
                       methods=None, skip_face_crop=False, target='cls',
                       num_frames=12):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if methods is None:
        methods = AVAILABLE_METHODS

    print(f"\n{'='*60}\n  FakeSTormer Explainability Analysis\n{'='*60}")
    model = build_and_load(model_key, device)

    # ── Match inference.py: multi-clip, multi-scale frame selection ──
    total_frames = max(4, (num_frames // 4) * 4)
    print(f"[INFO] Extracting {total_frames} frames from: {video_path}")
    raw_frames = extract_frames(video_path, total_frames)

    if skip_face_crop:
        print("[INFO] Skipping face detection — using raw frames as-is.")
        frames = raw_frames[:4]
        crop_margin = 15
    else:
        # Multi-clip, multi-scale search (same as inference.py)
        SCALES = [
            (1.3, 15),   # enlarge=1.3, margin=15
            (1.5, 0),    # enlarge=1.5, no margin
        ]
        num_clips = total_frames // 4
        best_decision = -1.0
        best_frames = None
        best_margin = 15
        best_info = ""

        print("[INFO] Searching best clip/scale (multi-clip, multi-scale) ...")
        for clip_idx in range(num_clips):
            start = clip_idx * 4
            clip_frames = raw_frames[start : start + 4]
            for enlarge, margin in SCALES:
                face_frames = crop_faces(clip_frames, enlarge=enlarge, device=device)
                if len(face_frames) != 4:
                    continue
                sp, cls, hm = _single_forward(model, face_frames, device, crop_margin=margin)
                cls_s = float(cls[0, 0])
                margin_str = f"margin={margin}" if margin > 0 else "no_margin"
                if cls_s > best_decision:
                    best_decision = cls_s
                    best_frames = face_frames
                    best_margin = margin
                    best_info = f"clip={clip_idx}, enlarge={enlarge}, {margin_str}"

        if best_decision < 0 or best_frames is None:
            print("[WARN] All clips failed — falling back to first 4 frames.")
            best_frames = raw_frames[:4]
            best_margin = 15
        else:
            print(f"[INFO] Best match: {best_info} (score={best_decision:.4f})")

        frames = best_frames
        crop_margin = best_margin

    inp = preprocess_frames(frames, crop_margin=crop_margin).to(device)
    B, C, T, H, W = inp.shape
    pH, pW = H // 16, W // 16

    store = AttentionStore(model)
    store.hook()
    results = {'frames': frames, 'attributions': {}, 'temporal_importance': None,
               'prediction': None, 'confidence': None}

    need_grads = any(m in methods for m in ['grad_att', 'grad_rollout', 'input_grad'])

    if need_grads:
        inp_g = inp.clone().detach().requires_grad_(True)
        model.zero_grad()
        with torch.enable_grad():
            outs = model(inp_g)
            out = outs[0] if isinstance(outs, list) else outs
            cls_p = torch.sigmoid(out['cls']).detach().cpu().item()
            results['prediction'] = 'FAKE' if cls_p > 0.45 else 'REAL'
            results['confidence'] = cls_p
            score = out['cls'].squeeze() if target == 'cls' else out['hm'].sum()
            score.backward(retain_graph=True)
        if 'input_grad' in methods and inp_g.grad is not None:
            g = inp_g.grad.detach()
            sal = (inp_g.detach() * g).abs().sum(dim=1)   # (1, T, H, W)
            results['attributions']['input_grad'] = sal[0].cpu().numpy()
            print("[INFO] ✓ Input × Gradient Saliency")
    else:
        with torch.no_grad():
            outs = model(inp)
            out = outs[0] if isinstance(outs, list) else outs
            cls_p = torch.sigmoid(out['cls']).detach().cpu().item()
            results['prediction'] = 'FAKE' if cls_p > 0.45 else 'REAL'
            results['confidence'] = cls_p

    print(f"[INFO] Prediction: {results['prediction']} ({cls_p*100:.2f}%)")

    if 'grad_att' in methods:
        results['attributions']['grad_att'] = compute_grad_attention(store, B, T, pH, pW)[0].cpu().numpy()
        print("[INFO] ✓ Gradient × Attention")
    if 'rollout' in methods:
        results['attributions']['rollout'] = compute_attention_rollout(store, B, T, pH, pW)[0].cpu().numpy()
        print("[INFO] ✓ Attention Rollout")
    if 'grad_rollout' in methods:
        results['attributions']['grad_rollout'] = compute_grad_rollout(store, B, T, pH, pW)[0].cpu().numpy()
        print("[INFO] ✓ Gradient-weighted Rollout")
    if 'last_layer' in methods:
        results['attributions']['last_layer'] = compute_last_layer_attention(store, B, T, pH, pW)[0].cpu().numpy()
        print("[INFO] ✓ Last-Layer Attention")

    # ── Temporal artifact analysis ──
    results['temporal_importance'] = compute_temporal_importance(store, B, T)

    temporal_artifacts = compute_temporal_artifact_maps(store, B, T, pH, pW)
    results['temporal_artifact_maps'] = temporal_artifacts
    if temporal_artifacts is not None:
        print("[INFO] ✓ Temporal Artifact Maps (Grad × Temporal Attention)")

    frame_pairs = compute_frame_pair_matrix(store, B, T)
    results['frame_pair_matrix'] = frame_pairs
    if frame_pairs is not None:
        print("[INFO] ✓ Frame-Pair Attention Matrix")

    store.restore(); store.clear()

    # Temporal difference saliency (needs separate forward, run after hooks removed)
    if need_grads:
        diff_sal = compute_temporal_diff_saliency(model, inp, target)
        results['temporal_diff_saliency'] = diff_sal
        print(f"[INFO] ✓ Temporal Difference Saliency ({len(diff_sal)} frame pairs)")
    else:
        results['temporal_diff_saliency'] = None

    return results

# ═══════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════

def _norm(m):
    lo, hi = m.min(), m.max()
    return (m - lo) / (hi - lo + 1e-8)

def _overlay(frame, attr, alpha=0.5):
    h, w = frame.shape[:2]
    a = np.clip(cv2.resize(_norm(attr), (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
    hm = (cm.jet(a)[:, :, :3] * 255).astype(np.uint8)
    return cv2.addWeighted(frame, 1 - alpha, hm, alpha, 0), hm, a


def save_single_method(results, key, out_dir='output/explainability'):
    os.makedirs(out_dir, exist_ok=True)
    frames, attr = results['frames'], results['attributions'][key]
    T = len(frames)
    fig, axes = plt.subplots(2, T, figsize=(5 * T, 10))
    if T == 1: axes = axes.reshape(2, 1)
    for i in range(T):
        fr = np.array(frames[i])
        ov, _, _ = _overlay(fr, attr[i])
        axes[0, i].imshow(fr); axes[0, i].set_title(f'Frame {i+1}', fontsize=14, fontweight='bold'); axes[0, i].axis('off')
        axes[1, i].imshow(ov); axes[1, i].set_title(f'Attribution {i+1}', fontsize=14); axes[1, i].axis('off')
    fig.suptitle(f"{METHOD_NAMES.get(key, key)}  ({results['prediction']} Confidence: {results['confidence']*100:.2f}%)",
                 fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(out_dir, f'attribution_{key}.png')
    fig.savefig(p, dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)
    print(f"[SAVED] {p}"); return p


def save_comparison(results, out_dir='output/explainability'):
    os.makedirs(out_dir, exist_ok=True)
    frames = results['frames']
    methods = list(results['attributions'].keys())
    T, nM = len(frames), len(methods)
    nR = 1 + nM
    fig, axes = plt.subplots(nR, T, figsize=(5 * T, 4 * nR))
    if T == 1: axes = axes.reshape(nR, 1)
    for i in range(T):
        fr = np.array(frames[i])
        axes[0, i].imshow(fr); axes[0, i].set_title(f'Frame {i+1}', fontsize=13, fontweight='bold'); axes[0, i].axis('off')
    for r, mk in enumerate(methods, start=1):
        for i in range(T):
            fr = np.array(frames[i])
            ov, _, _ = _overlay(fr, results['attributions'][mk][i])
            axes[r, i].imshow(ov); axes[r, i].axis('off')
            if i == 0:
                axes[r, i].set_ylabel(METHOD_NAMES.get(mk, mk), fontsize=11, fontweight='bold', rotation=90, labelpad=15)
    fig.suptitle(f"FakeSTormer Explainability — {results['prediction']} ({results['confidence']*100:.2f}%)",
                 fontsize=18, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(out_dir, 'attribution_comparison.png')
    fig.savefig(p, dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)
    print(f"[SAVED] {p}"); return p


def save_temporal_chart(results, out_dir='output/explainability'):
    if results['temporal_importance'] is None:
        return None
    os.makedirs(out_dir, exist_ok=True)
    t = results['temporal_importance']
    T = len(t)
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, T))
    bars = ax.bar(range(T), t, color=colors, edgecolor='white', linewidth=1.5)
    ax.set_xlabel('Frame'); ax.set_ylabel('Importance')
    ax.set_title('Temporal Attention per Frame', fontsize=14, fontweight='bold')
    ax.set_xticks(range(T)); ax.set_xticklabels([f'Frame {i+1}' for i in range(T)])
    for b, v in zip(bars, t):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.003, f'{v:.3f}', ha='center', fontsize=11)
    plt.tight_layout()
    p = os.path.join(out_dir, 'temporal_importance.png')
    fig.savefig(p, dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)
    print(f"[SAVED] {p}"); return p


def save_temporal_artifacts(results, out_dir='output/explainability'):
    """Save temporal artifact heatmaps, frame-pair matrix, and diff saliency."""
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    frames = results['frames']
    T = len(frames)
    pred = results['prediction']
    conf = results['confidence']

    # ── 1. Temporal Artifact Maps (Grad × Temporal Attention) ──
    t_artifacts = results.get('temporal_artifact_maps')
    if t_artifacts is not None:
        fig, axes = plt.subplots(2, T, figsize=(5 * T, 10))
        if T == 1: axes = axes.reshape(2, 1)
        for i in range(T):
            fr = np.array(frames[i])
            ov, _, _ = _overlay(fr, t_artifacts[i], alpha=0.55)
            axes[0, i].imshow(fr)
            axes[0, i].set_title(f'Frame {i+1}', fontsize=14, fontweight='bold')
            axes[0, i].axis('off')
            axes[1, i].imshow(ov)
            axes[1, i].set_title(f'Temporal Artifact {i+1}', fontsize=14)
            axes[1, i].axis('off')
        fig.suptitle(
            f'Temporal Artifact Maps — Where cross-frame inconsistencies are detected\n'
            f'{pred} ({conf*100:.2f}%)',
            fontsize=16, fontweight='bold', y=1.0)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        p = os.path.join(out_dir, 'temporal_artifact_maps.png')
        fig.savefig(p, dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)
        print(f"[SAVED] {p}"); saved.append(p)

    # ── 2. Frame-Pair Attention Matrix ──
    pair_mat = results.get('frame_pair_matrix')
    if pair_mat is not None:
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(pair_mat, cmap='YlOrRd', interpolation='nearest')
        ax.set_xticks(range(T)); ax.set_yticks(range(T))
        ax.set_xticklabels([f'Frame {i+1}' for i in range(T)], fontsize=12)
        ax.set_yticklabels([f'Frame {i+1}' for i in range(T)], fontsize=12)
        ax.set_xlabel('Target Frame', fontsize=13)
        ax.set_ylabel('Source Frame', fontsize=13)
        # Annotate cells
        for i in range(T):
            for j in range(T):
                ax.text(j, i, f'{pair_mat[i, j]:.4f}', ha='center', va='center',
                        fontsize=11, color='black' if pair_mat[i, j] < pair_mat.max() * 0.7 else 'white')
        plt.colorbar(im, ax=ax, shrink=0.8, label='Grad × Attention')
        ax.set_title(f'Frame-Pair Temporal Attention\n{pred} ({conf*100:.2f}%)',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        p = os.path.join(out_dir, 'frame_pair_matrix.png')
        fig.savefig(p, dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)
        print(f"[SAVED] {p}"); saved.append(p)

    # ── 3. Temporal Difference Saliency ──
    diff_sal = results.get('temporal_diff_saliency')
    if diff_sal is not None and len(diff_sal) > 0:
        n_pairs = len(diff_sal)
        fig, axes = plt.subplots(2, n_pairs, figsize=(5 * n_pairs, 10))
        if n_pairs == 1: axes = axes.reshape(2, 1)
        for i in range(n_pairs):
            fr1 = np.array(frames[i])
            fr2 = np.array(frames[i + 1])
            # Ensure same size (face crops may differ slightly)
            h = min(fr1.shape[0], fr2.shape[0])
            w = min(fr1.shape[1], fr2.shape[1])
            fr1 = cv2.resize(fr1, (w, h))
            fr2 = cv2.resize(fr2, (w, h))
            # Show frame difference
            diff_rgb = np.abs(fr1.astype(float) - fr2.astype(float)).astype(np.uint8)
            diff_rgb = np.clip(diff_rgb * 3, 0, 255).astype(np.uint8)  # amplify for visibility
            axes[0, i].imshow(diff_rgb)
            axes[0, i].set_title(f'|Frame {i+1} − Frame {i+2}|', fontsize=13, fontweight='bold')
            axes[0, i].axis('off')
            # Saliency overlay on average of both frames
            avg_frame = ((fr1.astype(float) + fr2.astype(float)) / 2).astype(np.uint8)
            ov, _, _ = _overlay(avg_frame, diff_sal[i], alpha=0.55)
            axes[1, i].imshow(ov)
            axes[1, i].set_title(f'Diff Saliency {i+1}→{i+2}', fontsize=13)
            axes[1, i].axis('off')
        fig.suptitle(
            f'Temporal Difference Saliency — Which inter-frame changes drive FAKE prediction\n'
            f'{pred} ({conf*100:.2f}%)',
            fontsize=16, fontweight='bold', y=1.0)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        p = os.path.join(out_dir, 'temporal_diff_saliency.png')
        fig.savefig(p, dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)
        print(f"[SAVED] {p}"); saved.append(p)

    return saved


def save_all(results, out_dir='output/explainability'):
    saved = [save_single_method(results, k, out_dir) for k in results['attributions']]
    if len(results['attributions']) > 1:
        saved.append(save_comparison(results, out_dir))
    tp = save_temporal_chart(results, out_dir)
    if tp: saved.append(tp)
    # Temporal artifact visualizations
    ta = save_temporal_artifacts(results, out_dir)
    saved.extend(ta)
    return saved

# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description='FakeSTormer Transformer Explainability')
    p.add_argument('--video', '-v', required=True)
    p.add_argument('--model', '-m', default='c23', choices=['c0', 'c23'])
    p.add_argument('--method', default='all', help=f'Comma-separated: {",".join(AVAILABLE_METHODS)}, or all')
    p.add_argument('--device', '-d', default=None)
    p.add_argument('--no_face_crop', action='store_true')
    p.add_argument('--output_dir', '-o', default='output/explainability')
    p.add_argument('--target', default='cls', choices=['cls', 'hm'])
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.video):
        print(f"[ERROR] Video not found: {args.video}"); sys.exit(1)
    methods = AVAILABLE_METHODS if args.method == 'all' else [m.strip() for m in args.method.split(',')]
    results = run_explainability(args.video, args.model, args.device, methods, args.no_face_crop, args.target)
    saved = save_all(results, args.output_dir)
    print(f"\n{'='*60}\n  Done! {len(saved)} files → {args.output_dir}/\n{'='*60}")


if __name__ == '__main__':
    main()
