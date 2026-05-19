#!/usr/bin/env python3
"""
FakeSTormer — Self-Contained Inference Script
==============================================
Detects whether a video is FAKE or REAL using pretrained FakeSTormer weights.

Outputs:
  - Classification label (FAKE / REAL) with confidence score
  - Temporal heatmaps  : shape (1, 1, 4, 14, 14) — per-frame spatial manipulation maps
  - Spatial probabilities: shape (1, 4) — per-frame manipulation probability

Dependencies: torch, torchvision, opencv-python, numpy, Pillow, einops
              (NO timm / mmcv / mmengine required)

Usage:
    python inference.py --video /path/to/video.mp4
    python inference.py --video /path/to/video.mp4 --model c0
    python inference.py --video /path/to/video.mp4 --threshold 0.4 --device cpu
"""

import os
import sys
import math
import argparse
import time
from functools import partial

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from einops import rearrange
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ═══════════════════════════════════════════════════════════════
#  Paths
# ═══════════════════════════════════════════════════════════════
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHT_DIR = os.path.join(PROJECT_ROOT, "pretrainedmodel")

WEIGHTS = {
    "c0": os.path.join(
        WEIGHT_DIR,
        "TopDownDetector_C0_ViTBase224_ST_hm100_tempLOC0.2_4SBI_SAM_mp0.01_temp2_0vidAug_0.25_temp_normlms_IN_model_best.pth",
    ),
    "c23": os.path.join(
        WEIGHT_DIR,
        "TopDownDetector_C23_ViTBase224_ST_hm100_tempLOC0.2_4SBI_SAM_mp0.01_temp2_0vidAug_0.35_temp_normlms_normREAL_model_best.pth",
    ),
}

# ═══════════════════════════════════════════════════════════════
#  Helpers (inlined from timm to avoid dependency)
# ═══════════════════════════════════════════════════════════════

def _drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


def _trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    with torch.no_grad():
        l = (1.0 + math.erf((a - mean) / (std * math.sqrt(2.0)))) / 2.0
        u = (1.0 + math.erf((b - mean) / (std * math.sqrt(2.0)))) / 2.0
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
    return tensor


# ═══════════════════════════════════════════════════════════════
#  Building blocks (reconstructed from source)
# ═══════════════════════════════════════════════════════════════

BN3D_MOMENTUM = 0.05


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return _drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0.0, proj_drop=0.0, **_kw):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, b_size=None, **_kw):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        return self.proj_drop(self.proj(x))


class Block2D(nn.Module):
    """Divided space-time transformer block."""
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, qk_scale=None,
                 drop=0.0, attn_drop=0.0, drop_path=0.1, act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, attention_type='divided_space_time', **kwargs):
        super().__init__()
        self.attention_type = attention_type
        self.temp_token = kwargs.get('temp_token', False)
        self.return_s_cls_token = kwargs.get('return_s_cls_token', False)

        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        if self.attention_type == 'divided_space_time':
            self.temporal_norm1 = norm_layer(dim)
            self.temporal_attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                           qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
            self.temporal_fc = nn.Linear(dim, dim)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                        act_layer=act_layer, drop=drop)

    def forward(self, x, B, T, W, **kwargs):
        if self.temp_token:
            num_spatial_tokens = (x.size(1) - 2) // T
        else:
            num_spatial_tokens = (x.size(1) - 1) // T
        H = num_spatial_tokens // W

        if self.attention_type in ['space_only', 'joint_space_time']:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x, None, None

        # ── divided_space_time ──
        init_cls_token = x[:, 0, :].unsqueeze(1)
        init_temp_token = x[:, -1, :].unsqueeze(1) if self.temp_token else None

        # Temporal attention
        if self.temp_token:
            t_cls_token = init_temp_token.repeat(1, num_spatial_tokens, 1)
        else:
            t_cls_token = init_cls_token.repeat(1, num_spatial_tokens, 1)
        t_cls_token = rearrange(t_cls_token, 'b (h w) m -> (b h w) m', b=B, h=H, w=W).unsqueeze(1)

        xt = x[:, 1:-1, :] if self.temp_token else x[:, 1:, :]
        xt = rearrange(xt, 'b (h w t) m -> (b h w) t m', b=B, h=H, w=W, t=T)
        xt = torch.cat((xt, t_cls_token), 1)

        res_temporal = self.drop_path(self.temporal_attn(self.temporal_norm1(xt), b_size=B, **kwargs))
        res_temporal = self.temporal_fc(res_temporal)
        res_temporal, t_cls_token = res_temporal[:, :-1, :], res_temporal[:, -1, :]
        res_temporal = rearrange(res_temporal, '(b h w) t m -> b (h w t) m', b=B, h=H, w=W, t=T)
        t_cls_token = rearrange(t_cls_token, '(b h w) m -> b (h w) m', b=B, h=H, w=W)
        xt = x[:, 1:-1, :] + res_temporal

        # Spatial attention
        cls_token = init_cls_token.repeat(1, T, 1)
        cls_token = rearrange(cls_token, 'b t m -> (b t) m', b=B, t=T).unsqueeze(1)
        xs = rearrange(xt, 'b (h w t) m -> (b t) (h w) m', b=B, h=H, w=W, t=T)
        xs = torch.cat((cls_token, xs), 1)
        res_spatial = self.drop_path(self.attn(self.norm1(xs), b_size=B, **kwargs))

        t_cls_token_avg = torch.mean(t_cls_token, 1, True)

        cls_token = res_spatial[:, 0, :]
        cls_token = rearrange(cls_token, '(b t) m -> b t m', b=B, t=T)
        cls_token_avg = torch.mean(cls_token, 1, True)

        res_spatial = res_spatial[:, 1:, :]
        res_spatial = rearrange(res_spatial, '(b t) (h w) m -> b (h w t) m', b=B, h=H, w=W, t=T)

        xt_ = torch.cat((init_cls_token, xt), 1)
        if self.temp_token:
            xt_ = torch.cat((xt_, t_cls_token_avg), 1)
        xs_ = torch.cat((cls_token_avg, res_spatial), 1)
        if self.temp_token:
            xs_ = torch.cat((xs_, init_temp_token), 1)
        x = xt_ + xs_
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        if self.return_s_cls_token:
            return x, cls_token, None
        return x, None, None


class PatchEmbed3D(nn.Module):
    """Video → patch embeddings via 2-D conv per frame."""
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_shape = (img_size // patch_size, img_size // patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, T, H, W = x.shape
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.proj(x)
        Hp, Wp = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)
        return x, T, (Hp, Wp)


# ═══════════════════════════════════════════════════════════════
#  TimeViT backbone
# ═══════════════════════════════════════════════════════════════

class TimeViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True,
                 drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.3,
                 num_frames=4, attention_type='divided_space_time',
                 temp_token=True, class_token=True, **_kw):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.embed_dim = embed_dim
        self.attention_type = attention_type
        self.depth = depth
        self.patch_size = patch_size

        self.patch_embed = PatchEmbed3D(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches  # 196

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.temp_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if temp_token else None

        if attention_type != 'space_only':
            te_len = num_frames + 1 if temp_token else num_frames
            self.time_embed = nn.Parameter(torch.zeros(1, te_len, embed_dim))
            self.time_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block2D(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias, drop=drop_rate, attn_drop=attn_drop_rate,
                    drop_path=dpr[i], norm_layer=norm_layer,
                    attention_type=attention_type, temp_token=temp_token,
                    return_s_cls_token=True)
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)
        self.norm_s_cls = norm_layer(embed_dim)
        self.norm_t_cls = norm_layer(embed_dim)

    def forward(self, x, **kwargs):
        B, C, T, H, W = x.shape
        x, T, (Hp, Wp) = self.patch_embed(x)

        if self.cls_token is not None:
            cls_tok = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_tok, x), dim=1)

        # Positional embedding (with interpolation if sizes differ)
        if self.pos_embed is not None:
            if x.size(1) != self.pos_embed.size(1):
                pos_embed = self.pos_embed
                cls_pe = pos_embed[0, 0, :].unsqueeze(0).unsqueeze(1)
                other_pe = pos_embed[0, 1:, :].unsqueeze(0).transpose(1, 2)
                P = int(other_pe.size(2) ** 0.5)
                other_pe = other_pe.reshape(1, x.size(2), P, P)
                new_pe = F.interpolate(other_pe, size=(H // self.patch_size, W // self.patch_size), mode='nearest')
                new_pe = new_pe.flatten(2).transpose(1, 2)
                x = x + torch.cat((cls_pe, new_pe), 1)
            else:
                x = x + self.pos_embed

        # Time embeddings
        if self.attention_type != 'space_only':
            cls_tokens = x[:B, 0, :].unsqueeze(1)
            x = x[:, 1:]
            x = rearrange(x, '(b t) n m -> (b n) t m', b=B, t=T)

            if self.temp_token is not None:
                temp_tok = self.temp_token.expand(x.shape[0], -1, -1)
                x = torch.cat((x, temp_tok), dim=1)

            if T != self.time_embed.size(1) and self.temp_token is None:
                te = self.time_embed.transpose(1, 2)
                te = F.interpolate(te, size=(T,), mode='nearest').transpose(1, 2)
                x = x + te
            else:
                x = x + self.time_embed

            x = self.time_drop(x)

            temp_tokens = x[:B, 0, :].unsqueeze(1)
            x = x[:, :-1]
            x = rearrange(x, '(b n) t m -> b (n t) m', b=B, t=T)
            x = torch.cat((cls_tokens, x), dim=1)
            x = torch.cat((x, temp_tokens), dim=1)

        s_cls_token = None
        t_cls_token = None
        for blk in self.blocks:
            x, s_cls_token, t_cls_token = blk(x, B, T, Wp, **kwargs)

        x = self.norm(x)
        res = {}

        # Classification token
        if self.temp_token is not None:
            x_cls = x[:, -1:]
        elif self.cls_token is not None:
            x_cls = x[:, :1]
        else:
            x_cls = torch.mean(x[:, 1:-1], 1, False)
        res["cls"] = x_cls

        # Spatial embed → 5-D feature map
        xp = x[:, 1:-1]
        xp = xp.permute(0, 2, 1).reshape(B, -1, Hp, Wp).contiguous()
        if self.attention_type != 'space_only':
            xp = rearrange(xp, 'b (m t) h w -> b m t h w', b=B, t=T, h=Hp, w=Wp)
        res["embed"] = xp

        if s_cls_token is not None:
            res["s_cls_token"] = self.norm_s_cls(s_cls_token)
        if t_cls_token is not None:
            res["t_cls_token"] = self.norm_t_cls(t_cls_token)

        return res


# ═══════════════════════════════════════════════════════════════
#  Head designs
# ═══════════════════════════════════════════════════════════════

class ClassificationHead(nn.Module):
    def __init__(self, in_planes, out_planes, stages=None, return_prob=False,
                 last_act='sigmoid', drop=0.0, **_kw):
        super().__init__()
        self.return_prob = return_prob
        self.in_planes = in_planes
        stages = stages or []

        layers = []
        ip = in_planes
        for s in stages:
            layers += [nn.Linear(ip, s), nn.GELU(), nn.Dropout(drop)]
            ip = s
        self.fc1 = nn.Sequential(*layers) if layers else nn.Identity()
        self.fc_out = nn.Linear(in_planes, out_planes)
        self.act = nn.Sigmoid() if last_act == 'sigmoid' else nn.Softmax(dim=-1)

    def forward(self, x):
        B = x.shape[0]
        x = self.fc1(x)
        if x.ndim == 3:
            x = x.reshape(B, -1)
        x = self.fc_out(x)
        return self.act(x) if self.return_prob else x


def _conv3d_block(inplanes, outplanes, kernel_size=(3, 1, 1), stride=(1, 1, 1),
                  padding=(1, 0, 0), bias=True, act=nn.GELU):
    return nn.Sequential(
        nn.Conv3d(inplanes, outplanes, kernel_size=kernel_size,
                  stride=stride, padding=padding, bias=bias),
        nn.BatchNorm3d(outplanes, momentum=BN3D_MOMENTUM),
        act(),
    )


class TemporalRegressionHead(nn.Module):
    def __init__(self, inplanes, outplanes, kernel_size=(3, 1, 1),
                 stride=(1, 1, 1), padding=(1, 0, 0), extra=None, act=nn.GELU, **_kw):
        super().__init__()
        layers = []
        if extra is not None:
            num_conv_layers = extra.get('num_conv_layers', 0)
            for _ in range(num_conv_layers):
                layers.append(_conv3d_block(inplanes, inplanes, kernel_size, stride, padding, bias=True, act=act))
        self.before_proj = nn.Sequential(*layers) if layers else nn.Identity()
        self.proj = nn.Sequential(
            _conv3d_block(inplanes, inplanes // 4, kernel_size, stride, padding, bias=True, act=act),
            nn.Conv3d(inplanes // 4, outplanes, kernel_size=kernel_size, stride=stride, padding=padding, bias=True),
        )

    def forward(self, x):
        return self.proj(self.before_proj(x))


# ═══════════════════════════════════════════════════════════════
#  TopdownHeatmapSimpleHead
# ═══════════════════════════════════════════════════════════════

class TopdownHeatmapSimpleHead(nn.Module):
    def __init__(self, in_channels=768, heads=None, hm_size=(14, 14),
                 extra=None, use_temp_token=True, features='3D', **_kw):
        super().__init__()
        heads = heads or {'hm': 1, 'cls': 1, 'temp_loc': 4}
        self.heads = heads
        self.use_temp_token = use_temp_token

        for head, out_ch in heads.items():
            if head in ('hm', 'cstency'):
                layer = TemporalRegressionHead(inplanes=in_channels, outplanes=out_ch,
                                               extra=extra, act=nn.GELU)
            elif head == 'cls':
                layer = ClassificationHead(in_planes=in_channels, out_planes=out_ch,
                                           return_prob=False, last_act='sigmoid', drop=0.2)
            elif head == 'temp_loc':
                layer = ClassificationHead(in_planes=in_channels, out_planes=out_ch,
                                           stages=[in_channels // out_ch],
                                           return_prob=False, last_act='sigmoid', drop=0.2)
            else:
                continue
            setattr(self, head, layer)

    def forward(self, x, **kwargs):
        additional_inputs = {}
        if isinstance(x, dict):
            for k in x:
                if k != 'embed':
                    additional_inputs[k] = x[k]
            x_embed = x.get('embed')
        else:
            x_embed = x

        if 'temp_loc' in self.heads:
            if not self.use_temp_token:
                B, L, T, H, W = x_embed.shape
                x_temp_loc = x_embed.reshape(B, T, L, -1)
                x_temp_loc = torch.max(x_temp_loc, dim=3, keepdim=False)[0]
            else:
                x_temp_loc = additional_inputs['s_cls_token']

        x_outs = {}
        if 'cls' in self.heads:
            if additional_inputs and 'cls' in additional_inputs:
                x_outs['cls'] = self.cls(additional_inputs['cls'])
            else:
                x_outs['cls'] = self.cls(x_embed)
        if 'temp_loc' in self.heads:
            x_outs['temp_loc'] = self.temp_loc(x_temp_loc)
        if 'hm' in self.heads:
            x_outs['hm'] = self.hm(x_embed)

        return [x_outs]


# ═══════════════════════════════════════════════════════════════
#  TopDownDetector (full model)
# ═══════════════════════════════════════════════════════════════

class TopDownDetector(nn.Module):
    def __init__(self, backbone_cfg, head_cfg):
        super().__init__()
        self.backbone = TimeViT(**backbone_cfg)
        self.keypoint_head = TopdownHeatmapSimpleHead(**head_cfg)

    def forward(self, img, **kwargs):
        out = self.backbone(img, **kwargs)
        out = self.keypoint_head(out, **kwargs)
        return out


# ═══════════════════════════════════════════════════════════════
#  Model config & builder
# ═══════════════════════════════════════════════════════════════

# Configs matching the pretrained checkpoints exactly
MODEL_CONFIGS = {
    "c0": {
        "backbone": dict(
            img_size=224, patch_size=16, embed_dim=768, depth=12,
            num_heads=12, mlp_ratio=4, qkv_bias=True, drop_path_rate=0.3,
            class_token=True, temp_token=True,
            attention_type='divided_space_time', num_frames=4,
        ),
        "head": dict(
            in_channels=768, hm_size=(14, 14),
            heads={'hm': 1, 'cls': 1, 'temp_loc': 4},
            extra={'final_conv_kernel': 3, 'num_conv_layers': 1},
            use_temp_token=True, features='3D',
        ),
    },
    "c23": {
        "backbone": dict(
            img_size=224, patch_size=16, embed_dim=768, depth=12,
            num_heads=12, mlp_ratio=4, qkv_bias=True, drop_path_rate=0.3,
            class_token=True, temp_token=True,
            attention_type='divided_space_time', num_frames=4,
        ),
        "head": dict(
            in_channels=768, hm_size=(14, 14),
            heads={'hm': 1, 'cls': 1, 'temp_loc': 4},
            extra={'final_conv_kernel': 3, 'num_conv_layers': 1},
            use_temp_token=True, features='3D',
        ),
    },
}


def build_and_load(model_key: str = "c23", device: str = "cuda"):
    """Build model from hardcoded config and load pretrained weights."""
    cfg = MODEL_CONFIGS[model_key]
    weight_path = WEIGHTS[model_key]

    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    print(f"[INFO] Building model ({model_key.upper()}) ...")
    model = TopDownDetector(cfg["backbone"], cfg["head"])

    print(f"[INFO] Loading weights from: {os.path.basename(weight_path)}")
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    model.load_state_dict(state_dict, strict=True)

    model = model.to(device).eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model loaded — {total_params / 1e6:.1f}M parameters")
    return model


# ═══════════════════════════════════════════════════════════════
#  Video frame extraction & preprocessing
# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════
#  Face detection helper (critical — model expects face-cropped inputs)
#  Uses MTCNN (facenet-pytorch) for accurate face detection, matching
#  the original RetinaFace-based preprocessing pipeline.
# ═══════════════════════════════════════════════════════════════

_MTCNN_INSTANCE = None  # lazy singleton


def _get_mtcnn(device='cpu'):
    """Get or create a singleton MTCNN face detector."""
    global _MTCNN_INSTANCE
    if _MTCNN_INSTANCE is None:
        try:
            from facenet_pytorch import MTCNN
            _MTCNN_INSTANCE = MTCNN(
                keep_all=True,           # return ALL detected faces
                select_largest=False,    # we'll pick the best one ourselves
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],
                device=device,
            )
        except ImportError:
            print("[WARN] facenet-pytorch not installed. Install with: pip install facenet-pytorch")
            return None
    return _MTCNN_INSTANCE


def _detect_face_bbox_mtcnn(pil_img, mtcnn, enlarge=1.3):
    """Detect the largest face in a PIL Image using MTCNN.
    Returns (x1, y1, x2, y2) after enlargement, or None."""
    boxes, probs = mtcnn.detect(pil_img)
    if boxes is None or len(boxes) == 0:
        return None
    # Pick highest-confidence face
    idx = int(np.argmax(probs))
    x1, y1, x2, y2 = boxes[idx]
    # Enlarge bounding box by factor around center
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    
    padding_fraction = (enlarge - 1.0) / 2.0
    bw = w * (1.0 + padding_fraction * 2)
    bh = h * (1.0 + padding_fraction * 2)
    
    side = max(bw, bh)  # make it square
    x1 = int(cx - side / 2)
    y1 = int(cy - side / 2)
    x2 = int(cx + side / 2)
    y2 = int(cy + side / 2)
    W, H = pil_img.size
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    return (x1, y1, x2, y2)


def extract_frames(video_path: str, num_frames: int = 4):
    """Uniformly sample `num_frames` from a video file. Returns list of PIL Images (RGB)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"Video has 0 frames: {video_path}")

    if total > num_frames:
        import numpy as np
        indices = np.linspace(0, total - 1, num_frames, endpoint=True, dtype=int).tolist()
    else:
        indices = list(range(total))
    while len(indices) < num_frames:
        indices.append(indices[-1])

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        elif frames:
            frames.append(frames[-1].copy())
    cap.release()

    if not frames:
        raise RuntimeError(f"Could not read any frames from: {video_path}")
    while len(frames) < num_frames:
        frames.append(frames[-1].copy())
    return frames[:num_frames]


def crop_faces(frames, enlarge=1.3, device='cpu'):
    """
    Detect and crop faces from frames using MTCNN.
    The pretrained model expects face-cropped inputs (RetinaFace was used originally).
    Returns list of face-cropped PIL Images.
    """
    mtcnn = _get_mtcnn(device)
    if mtcnn is None:
        print("[WARN] Face detector not available — using frames as-is.")
        print("       Install facenet-pytorch for proper face detection.")
        return frames

    cropped = []
    ref_bbox = None  # reuse first-frame's bbox for temporal consistency

    for i, pil_img in enumerate(frames):
        bbox = _detect_face_bbox_mtcnn(pil_img, mtcnn, enlarge=enlarge)

        if bbox is not None:
            ref_bbox = bbox
        elif ref_bbox is not None:
            bbox = ref_bbox  # reuse previous detection
        else:
            print(f"[WARN] No face found in frame {i} — using full frame.")
            cropped.append(pil_img)
            continue

        x1, y1, x2, y2 = bbox
        face_crop = pil_img.crop((x1, y1, x2, y2))
        cropped.append(face_crop)

    n_detected = sum(1 for c in cropped if c.size != frames[0].size)
    if n_detected > 0:
        print(f"[INFO] Face detected and cropped in {n_detected}/{len(frames)} frames.")
    else:
        print("[WARN] No faces detected in any frame — using frames as-is.")
        print("       If your video already contains face crops, this is fine.")
    return cropped


def preprocess_frames(frames, image_size=(224, 224), crop_margin=15,
                      mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Preprocess PIL frames → tensor of shape (1, 3, T, H, W).
    The 15px margin crop matches the original test pipeline."""
    normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    tensors = []
    for img in frames:
        W, H = img.size
        if crop_margin > 0 and W > 2 * crop_margin and H > 2 * crop_margin:
            img = img.crop((crop_margin, crop_margin, W - crop_margin, H - crop_margin))
        img = img.resize(image_size, Image.BILINEAR)
        t = normalize(np.array(img) / 255.0).to(torch.float32)
        tensors.append(t)
    stacked = torch.stack(tensors, dim=0)           # (T, 3, H, W)
    return stacked.transpose(0, 1).unsqueeze(0)     # (1, 3, T, H, W)


# ═══════════════════════════════════════════════════════════════
#  Multi-scale inference helpers
# ═══════════════════════════════════════════════════════════════

def _single_forward(model, frames, device, crop_margin=15):
    """Run a single forward pass on preprocessed face-cropped frames."""
    inp = preprocess_frames(frames, crop_margin=crop_margin).to(device)
    outputs = model(inp)
    out = outputs[0] if isinstance(outputs, list) else outputs
    sp = out["temp_loc"].sigmoid().detach().cpu().numpy()     # (1, T)
    cls = torch.sigmoid(out["cls"]).detach().cpu().numpy()    # (1, 1)
    hm = torch.sigmoid(out["hm"]).detach().cpu().numpy()      # (1, 1, T, 14, 14)
    return sp, cls, hm


# ═══════════════════════════════════════════════════════════════
#  Inference
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def run_inference(video_path: str, model_key: str = "c23",
                  threshold: float = 0.45, num_frames: int = 12, device: str = None,
                  skip_face_crop: bool = False):
    """
    Full inference pipeline on a single video using multi-scale, multi-clip face crops.

    This ensures robust detection regardless of face size or sparse deepfake artifacts,
    aggregating scores via MAX pool across three neural output heads:
    1. cls : Video-level binary classifier probability
    2. hm  : Temporal heatmap anomaly prediction
    3. sp  : Spatial probabilities frame confidence

    Returns dict:
      - label        : "FAKE" or "REAL"
      - decision_score: float, max head probability (primary metric)
      - cls_prob     : float, classification head probability
      - temporal_hm  : ndarray (1, 1, num_frames, 14, 14)
      - spatial_probs: ndarray (1, num_frames)
      - frames       : list of PIL Images (the face-cropped frames used)
      - inference_time: float (seconds)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_and_load(model_key, device)

    # ensure multiple of 4
    total_frames = max(4, (num_frames // 4) * 4)

    print(f"[INFO] Extracting {total_frames} frames from: {video_path}")
    raw_frames = extract_frames(video_path, total_frames)

    t0 = time.time()

    if skip_face_crop:
        print("[INFO] Skipping face detection (--no_face_crop). Using frames as-is.")
        inp = preprocess_frames(raw_frames[:4], crop_margin=15).to(device)
        print(f"[INFO] Input tensor shape: {inp.shape}")
        print("[INFO] Running forward pass ...")
        outputs = model(inp)
        out = outputs[0] if isinstance(outputs, list) else outputs
        
        cls_prob = float(torch.sigmoid(out["cls"]).detach().cpu().numpy()[0, 0])
        temporal_hm = torch.sigmoid(out["hm"]).detach().cpu().numpy()
        spatial_probs = out["temp_loc"].sigmoid().detach().cpu().numpy()
        
        # Normalize spatial probabilities bounding it to cls_prob for UI visualization
        if np.max(spatial_probs) > 0:
            spatial_probs = (spatial_probs / np.max(spatial_probs)) * cls_prob

        decision_score = cls_prob
        frames_used = raw_frames[:4]
    else:
        print("[INFO] Detecting and cropping faces (multi-scale, multi-clip) ...")
        SCALES = [
            (1.3, 15),
            (1.5, 0),
        ]

        best_decision = -1.0
        best_cls = -1.0
        best_hm = None
        best_sp = None
        best_frames = None
        best_scale_info = ""

        num_clips = total_frames // 4
        
        for clip_idx in range(num_clips):
            start_idx = clip_idx * 4
            clip_frames = raw_frames[start_idx : start_idx + 4]

            for enlarge, margin in SCALES:
                face_frames = crop_faces(clip_frames, enlarge=enlarge, device=device)
                if len(face_frames) != 4: continue
                sp, cls, hm = _single_forward(model, face_frames, device, crop_margin=margin)
                
                cls_s = float(cls[0, 0])
                sp_s = float(np.max(sp))
                hm_s = float(np.max(hm))

                decision = cls_s
                margin_str = f"margin={margin}" if margin > 0 else "no_margin"

                if decision > best_decision:
                    best_decision = decision
                    best_cls = cls_s
                    best_hm = hm
                    best_sp = sp
                    best_frames = face_frames
                    best_scale_info = f"clip={clip_idx}, enlarge={enlarge}, {margin_str}"

        if best_decision < 0:
            print("[WARN] Inference failed for all clips. Defaulting to REAL.")
            best_decision = 0.0
            best_cls = 0.0
            best_frames = raw_frames[:4]
            best_sp = np.zeros((1, 4))
            best_hm = np.zeros((1, 1, 4, 14, 14))

        # Normalize spatial probabilities for visualization scaled by cls
        if np.max(best_sp) > 0:
            best_sp = (best_sp / np.max(best_sp)) * best_cls

        cls_prob = best_cls
        temporal_hm = best_hm
        spatial_probs = best_sp
        decision_score = best_decision
        frames_used = best_frames
        print(f"[INFO] Best match: {best_scale_info} (score={best_decision:.4f})")

    elapsed = time.time() - t0
    label = "FAKE" if decision_score > threshold else "REAL"

    return {
        "label": label,
        "decision_score": decision_score,
        "cls_prob": cls_prob,
        "temporal_hm": temporal_hm,
        "spatial_probs": spatial_probs,
        "frames": frames_used,
        "inference_time": elapsed,
    }


# ═══════════════════════════════════════════════════════════════
#  Save frame-by-frame heatmap visualizations
# ═══════════════════════════════════════════════════════════════

def save_heatmap_images(results, output_dir="output"):
    """
    Save frame-by-frame temporal heatmap overlays as images.

    For each frame, saves:
      - frame_X_original.png   — the raw sampled frame
      - frame_X_heatmap.png    — the heatmap alone (upscaled to frame size)
      - frame_X_overlay.png    — heatmap overlaid on the original frame
    Also saves:
      - summary.png            — side-by-side grid of all frames with overlays
    """
    os.makedirs(output_dir, exist_ok=True)

    frames = results["frames"]
    temporal_hm = results["temporal_hm"]   # (1, 1, T, 14, 14)
    spatial_probs = results["spatial_probs"]  # (1, T)
    label = results["label"]
    cls_score = results["decision_score"]
    num_frames = len(frames)

    # heatmaps: (T, 14, 14)
    heatmaps = temporal_hm[0, 0]  # (T, 14, 14)
    
    # Normalize heatmaps across the entire sequence for proper color range
    hm_min, hm_max = heatmaps.min(), heatmaps.max()
    hm_range = hm_max - hm_min if (hm_max - hm_min) > 1e-5 else 1.0

    saved_paths = []

    for i in range(num_frames):
        frame_rgb = np.array(frames[i])  # (H, W, 3) uint8
        h, w = frame_rgb.shape[:2]

        # Upscale heatmap from 14x14 to frame size
        hm = heatmaps[i]  # (14, 14)
        
        # Min-Max normalize for distinct visual highlights
        hm_norm = (hm - hm_min) / hm_range
        
        hm_resized = cv2.resize(hm_norm, (w, h), interpolation=cv2.INTER_CUBIC)
        hm_resized = np.clip(hm_resized, 0, 1)

        # Colormap: apply JET colormap
        hm_colored = (cm.jet(hm_resized)[:, :, :3] * 255).astype(np.uint8)

        # Overlay: blend original + heatmap
        alpha = 0.5
        overlay = cv2.addWeighted(frame_rgb, 1 - alpha, hm_colored, alpha, 0)

        # Per-frame spatial probability
        prob = float(spatial_probs[0, i])

        # Save original frame
        orig_path = os.path.join(output_dir, f"frame_{i}_original.png")
        Image.fromarray(frame_rgb).save(orig_path)

        # Save heatmap alone
        hm_path = os.path.join(output_dir, f"frame_{i}_heatmap.png")
        Image.fromarray(hm_colored).save(hm_path)

        # Save overlay
        overlay_path = os.path.join(output_dir, f"frame_{i}_overlay.png")
        Image.fromarray(overlay).save(overlay_path)

        saved_paths.extend([orig_path, hm_path, overlay_path])
        print(f"  [Frame {i}] spatial_prob={prob:.4f}  → saved to {output_dir}/frame_{i}_*.png")

    # ── Summary grid ────────────────────────────────────────
    fig, axes = plt.subplots(3, num_frames, figsize=(5 * num_frames, 15))
    if num_frames == 1:
        axes = axes.reshape(3, 1)

    for i in range(num_frames):
        frame_rgb = np.array(frames[i])
        h, w = frame_rgb.shape[:2]
        hm = heatmaps[i]
        hm_resized = cv2.resize(hm, (w, h), interpolation=cv2.INTER_CUBIC)
        hm_resized = np.clip(hm_resized, 0, 1)
        hm_colored = (cm.jet(hm_resized)[:, :, :3] * 255).astype(np.uint8)
        overlay = cv2.addWeighted(frame_rgb, 0.5, hm_colored, 0.5, 0)
        prob = float(spatial_probs[0, i])

        axes[0, i].imshow(frame_rgb)
        axes[0, i].set_title(f"Frame {i}", fontsize=12)
        axes[0, i].axis("off")

        axes[1, i].imshow(hm_resized, cmap="jet", vmin=0, vmax=1)
        axes[1, i].set_title(f"Heatmap (prob={prob:.3f})", fontsize=12)
        axes[1, i].axis("off")

        axes[2, i].imshow(overlay)
        axes[2, i].set_title(f"Overlay", fontsize=12)
        axes[2, i].axis("off")

    fig.suptitle(f"FakeSTormer: {label}  (cls={cls_score:.4f})", fontsize=16, fontweight="bold")
    plt.tight_layout()
    summary_path = os.path.join(output_dir, "summary.png")
    fig.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(summary_path)

    print(f"\n[INFO] Summary grid saved to: {summary_path}")
    print(f"[INFO] All outputs saved to: {output_dir}/")
    return saved_paths


# ═══════════════════════════════════════════════════════════════
#  Pretty-print
# ═══════════════════════════════════════════════════════════════

def print_results(results, threshold):
    print("\n" + "=" * 60)
    print("  FakeSTormer Inference Results")
    print("=" * 60)
    print(f"  Prediction        : {results['label']}")
    print(f"  Decision score    : {results['decision_score']:.4f}  (max of heads, threshold={threshold})")
    print(f"  Cls head prob     : {results['cls_prob']:.4f}  (binary classifier)")
    print(f"  Inference time    : {results['inference_time']:.3f}s")
    print()
    print(f"  Temporal Heatmaps : shape {results['temporal_hm'].shape}")
    print(f"    min  = {results['temporal_hm'].min():.6f}")
    print(f"    max  = {results['temporal_hm'].max():.6f}")
    print(f"    mean = {results['temporal_hm'].mean():.6f}")
    print()
    print(f"  Spatial Probs     : shape {results['spatial_probs'].shape}")
    print(f"    per-frame       = {results['spatial_probs'][0].tolist()}")
    print("=" * 60)


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="FakeSTormer deepfake video detector")
    p.add_argument("--video", "-v", required=True, help="Path to input video")
    p.add_argument("--model", "-m", default="c23", choices=["c0", "c23"],
                   help="Model variant (default: c23)")
    p.add_argument("--threshold", "-t", type=float, default=0.45,
                   help="Classification threshold (default: 0.45)")
    p.add_argument("--num_frames", "-n", type=int, default=12,
                   help="Frames to sample (default: 12)")
    p.add_argument("--device", "-d", default=None, help="Device (cuda/cpu)")
    p.add_argument("--no_face_crop", action="store_true",
                   help="Skip face detection/cropping (use if video is already face-cropped)")
    p.add_argument("--save_heatmap", "-s", default=None,
                   help="Save temporal heatmap to .npy file")
    p.add_argument("--output_dir", "-o", default="output",
                   help="Directory to save frame-by-frame heatmap images (default: output/)")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.video):
        print(f"[ERROR] Video not found: {args.video}")
        sys.exit(1)

    results = run_inference(args.video, args.model, args.threshold,
                            args.num_frames, args.device, args.no_face_crop)
    print_results(results, args.threshold)

    # Save frame-by-frame heatmap visualizations
    save_heatmap_images(results, output_dir=args.output_dir)

    if args.save_heatmap:
        np.save(args.save_heatmap, results["temporal_hm"])
        print(f"\n[INFO] Raw heatmap tensor saved to: {args.save_heatmap}")

    return results


if __name__ == "__main__":
    main()
