# -*- coding: utf-8 -*-
"""Mạng PCDFusion (NeurIPS 2026): hợp nhất ảnh bằng khung suy luận Bayes có điều kiện (SwinV2 + 3 tầng P/C/D).
Nguồn: BIT-RuiLiu/PCDFusion (https://github.com/BIT-RuiLiu/PCDFusion), giữ nguyên kiến trúc gốc 100%."""
from __future__ import annotations

# --------------------------------------------------------
# Swin Transformer V2 with dynamic-size support
# Based on the official Microsoft implementation.
# Supports arbitrary HxW inputs at inference and training time when inputs are
# padded to the required divisibility.
# --------------------------------------------------------

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

try:
    from timm.layers import DropPath, to_2tuple
except ImportError:
    def to_2tuple(x):
        return x if isinstance(x, tuple) else (x, x)

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0):
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x):
            if self.drop_prob == 0.0 or not self.training:
                return x
            keep_prob = 1.0 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
            random_tensor.floor_()
            return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size: int):
    """
    x: (B, H, W, C)
    return: (num_windows * B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size: int, H: int, W: int):
    """
    windows: (num_windows * B, window_size, window_size, C)
    return: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.,
                 pretrained_window_size=(0, 0)):
        super().__init__()
        self.dim = dim
        self.window_size = to_2tuple(window_size)
        self.pretrained_window_size = to_2tuple(pretrained_window_size)
        self.num_heads = num_heads

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)

        self.cpb_mlp = nn.Sequential(
            nn.Linear(2, 512, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_heads, bias=False),
        )

        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(torch.meshgrid([relative_coords_h, relative_coords_w], indexing='ij'))
        relative_coords_table = relative_coords_table.permute(1, 2, 0).contiguous().unsqueeze(0)

        if self.pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (self.pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= max(self.window_size[0] - 1, 1)
            relative_coords_table[:, :, :, 1] /= max(self.window_size[1] - 1, 1)
        relative_coords_table *= 8
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(torch.abs(relative_coords_table) + 1.0) / np.log2(8)
        self.register_buffer("relative_coords_table", relative_coords_table)

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1))
        logit_scale = torch.clamp(self.logit_scale, max=math.log(1. / 0.01)).exp()
        attn = attn * logit_scale

        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
        relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)]
        relative_position_bias = relative_position_bias.view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, pretrained_window_size=0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= self.shift_size < self.window_size, "shift_size must be in [0, window_size)"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def _get_attn_mask(self, H, W, device, dtype):
        if self.shift_size == 0:
            return None
        img_mask = torch.zeros((1, H, W, 1), device=device, dtype=dtype)
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, f"input feature has wrong size: L={L}, HxW={H*W}"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        Hp, Wp = x.shape[1], x.shape[2]

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = self._get_attn_mask(Hp, Wp, x.device, x.dtype)
        else:
            shifted_x = x
            attn_mask = None

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=attn_mask)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchMerging(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, f"input feature has wrong size: L={L}, HxW={H*W}"
        x = x.view(B, H, W, C)

        pad_input = (H % 2 == 1) or (W % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        Hp, Wp = x.shape[1], x.shape[2]

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x, Hp // 2, Wp // 2


class BasicLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None,
                 use_checkpoint=False, pretrained_window_size=0):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                pretrained_window_size=pretrained_window_size,
            )
            for i in range(depth)
        ])
        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def forward(self, x, H, W):
        for blk in self.blocks:
            if self.use_checkpoint and x.requires_grad:
                x = checkpoint.checkpoint(lambda inp: blk(inp, H, W), x)
            else:
                x = blk(x, H, W)
        if self.downsample is not None:
            x, H, W = self.downsample(x, H, W)
        return x, H, W

    def _init_respostnorm(self):
        for blk in self.blocks:
            nn.init.constant_(blk.norm1.bias, 0)
            nn.init.constant_(blk.norm1.weight, 0)
            nn.init.constant_(blk.norm2.bias, 0)
            nn.init.constant_(blk.norm2.weight, 0)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        B, C, H, W = x.shape
        assert H % self.patch_size[0] == 0 and W % self.patch_size[1] == 0, \
            f"Input size {(H, W)} must be divisible by patch size {self.patch_size}."
        x = self.proj(x)
        Hp, Wp = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x, Hp, Wp


# -*- coding: utf-8 -*-

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# (BasicLayer, PatchEmbed defined above)


# ============================================================
# Core layers
# ============================================================

def build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    if dim % 4 != 0:
        raise ValueError(f'embed_dim must be divisible by 4 for 2D sin-cos embedding, got {dim}.')
    grid_h = torch.arange(h, device=device, dtype=torch.float32)
    grid_w = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_h, grid_w, indexing='ij')
    omega = torch.arange(dim // 4, device=device, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / max(dim // 4 - 1, 1)))
    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    return pos.unsqueeze(0)


def split_depth_into_stages(depth: int, stage_size: int = 2) -> List[int]:
    depth = max(int(depth), 1)
    stages = []
    remaining = depth
    while remaining > 0:
        cur = min(stage_size, remaining)
        stages.append(cur)
        remaining -= cur
    return stages


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PatchUnembed(nn.Module):
    def __init__(self, embed_dim: int, out_channels: int, patch_size: int = 8):
        super().__init__()
        self.proj = nn.ConvTranspose2d(embed_dim, out_channels, kernel_size=patch_size, stride=patch_size)

    def forward(self, tokens: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
        b, n, d = tokens.shape
        x = tokens.transpose(1, 2).reshape(b, d, hp, wp)
        return self.proj(x)


class CrossInjectBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor, ir_tokens: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h_ca, _ = self.cross_attn(h, ir_tokens, ir_tokens, need_weights=False)
        x = x + h_ca
        x = x + self.mlp(self.norm2(x))
        return x


# ============================================================
# ViT backbone
# ============================================================

class ViTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h_sa, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + h_sa
        x = x + self.mlp(self.norm2(x))
        return x


class ConvPatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 8):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        b, d, hp, wp = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        return tokens, hp, wp


class ViTCrossBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        patch_size: int,
        ir_token_dim: int,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.patch_embed = ConvPatchEmbed(in_channels, embed_dim, patch_size=patch_size)
        self.patch_unembed = PatchUnembed(embed_dim, in_channels, patch_size=patch_size)
        self.ir_proj = nn.Linear(ir_token_dim, embed_dim)
        self.blocks = nn.ModuleList([ViTBlock(embed_dim, num_heads, dropout, mlp_ratio) for _ in range(depth)])
        self.inject_blocks = nn.ModuleList([
            CrossInjectBlock(embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])
        self.refine = nn.Sequential(
            nn.Conv2d(in_channels, max(16, embed_dim // 4), 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(max(16, embed_dim // 4), in_channels, 3, 1, 1),
        )

    def forward(self, x_vis: torch.Tensor, ir_kv_tokens: List[torch.Tensor]) -> torch.Tensor:
        x_tokens, hp, wp = self.patch_embed(x_vis)
        pos = build_2d_sincos_pos_embed(hp, wp, x_tokens.shape[-1], x_tokens.device)
        x_tokens = x_tokens + pos
        ir_tokens = torch.cat([self.ir_proj(tok) for tok in ir_kv_tokens], dim=1)
        for blk, inject in zip(self.blocks, self.inject_blocks):
            x_tokens = blk(x_tokens)
            x_tokens = inject(x_tokens, ir_tokens)
        x = self.patch_unembed(x_tokens, hp, wp)
        return x + self.refine(x)


# ============================================================
# Swin backbone
# ============================================================

class SwinCrossBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        patch_size: int,
        ir_token_dim: int,
        window_size: int = 8,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(
            img_size=224,
            patch_size=patch_size,
            in_chans=in_channels,
            embed_dim=embed_dim,
            norm_layer=nn.LayerNorm,
        )
        self.patch_unembed = PatchUnembed(embed_dim, in_channels, patch_size=patch_size)
        self.ir_proj = nn.Linear(ir_token_dim, embed_dim)

        self.layers = nn.ModuleList()
        self.inject_blocks = nn.ModuleList()
        for stage_depth in split_depth_into_stages(depth, stage_size=2):
            self.layers.append(
                BasicLayer(
                    dim=embed_dim,
                    depth=stage_depth,
                    num_heads=num_heads,
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=dropout,
                    attn_drop=dropout,
                    drop_path=0.0,
                    norm_layer=nn.LayerNorm,
                    downsample=None,
                    use_checkpoint=use_checkpoint,
                    pretrained_window_size=0,
                )
            )
            self.inject_blocks.append(
                CrossInjectBlock(embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            )

        self.refine = nn.Sequential(
            nn.Conv2d(in_channels, max(16, embed_dim // 4), 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(max(16, embed_dim // 4), in_channels, 3, 1, 1),
        )

    def forward(self, x_vis: torch.Tensor, ir_kv_tokens: List[torch.Tensor]) -> torch.Tensor:
        x_tokens, hp, wp = self.patch_embed(x_vis)
        ir_tokens = torch.cat([self.ir_proj(tok) for tok in ir_kv_tokens], dim=1)
        for layer, inject in zip(self.layers, self.inject_blocks):
            x_tokens, hp, wp = layer(x_tokens, hp, wp)
            x_tokens = inject(x_tokens, ir_tokens)
        x = self.patch_unembed(x_tokens, hp, wp)
        return x + self.refine(x)




# ============================================================
# CNN backbone
# ============================================================


def _resolve_group_count(channels: int, max_groups: int = 8) -> int:
    groups = min(max_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(groups, 1)


class ConvGNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, k, s, p, bias=False),
            nn.GroupNorm(_resolve_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNResidualBlock(nn.Module):
    def __init__(self, channels: int, expansion: int = 2):
        super().__init__()
        hidden = channels * expansion
        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, 1, 0, bias=False),
            nn.GroupNorm(_resolve_group_count(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.GroupNorm(_resolve_group_count(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, 1, 0, bias=False),
            nn.GroupNorm(_resolve_group_count(channels), channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class CNNDownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvGNAct(in_channels, out_channels, 3, 2, 1),
            CNNResidualBlock(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNUpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.proj = ConvGNAct(in_channels + skip_channels, out_channels, 3, 1, 1)
        self.res = CNNResidualBlock(out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.proj(x)
        return self.res(x)


class IRTokenPyramidDecoder(nn.Module):
    """
    Decode multi-scale IR token lists from IREncoder back into a full-resolution feature map.
    Expected stages are strides 2, 4, 8 and 16. This keeps CNN compatible with
    backbone(x_vis, ir_kv_tokens).
    """

    def __init__(self, ir_token_dim: int, hidden: int, num_stages: int = 4):
        super().__init__()
        self.stage_scales = [2, 4, 8, 16][:num_stages]
        self.proj = nn.ModuleList([nn.Linear(ir_token_dim, hidden) for _ in self.stage_scales])
        self.fuse = nn.Sequential(
            ConvGNAct(hidden * len(self.stage_scales), hidden, 3, 1, 1),
            CNNResidualBlock(hidden),
            ConvGNAct(hidden, hidden, 3, 1, 1),
        )

    @staticmethod
    def _infer_hw(num_tokens: int, ref_h: int, ref_w: int, scale: int) -> Tuple[int, int]:
        h = max(ref_h // scale, 1)
        w = max(ref_w // scale, 1)
        if h * w == num_tokens:
            return h, w
        target_ratio = ref_h / max(ref_w, 1)
        best_h, best_w = 1, num_tokens
        best_score = float('inf')
        for cand_h in range(1, int(num_tokens ** 0.5) + 2):
            if num_tokens % cand_h != 0:
                continue
            cand_w = num_tokens // cand_h
            for hh, ww in ((cand_h, cand_w), (cand_w, cand_h)):
                score = abs((hh / max(ww, 1)) - target_ratio)
                if score < best_score:
                    best_score = score
                    best_h, best_w = hh, ww
        return best_h, best_w

    def forward(self, ir_kv_tokens: List[torch.Tensor], target_h: int, target_w: int) -> torch.Tensor:
        if len(ir_kv_tokens) < len(self.stage_scales):
            raise ValueError(
                f'CNN backbone expects at least {len(self.stage_scales)} IR token stages, '
                f'but got {len(ir_kv_tokens)}.'
            )
        maps = []
        for tok, proj, scale in zip(ir_kv_tokens, self.proj, self.stage_scales):
            b, n, _ = tok.shape
            h, w = self._infer_hw(n, target_h, target_w, scale)
            feat = proj(tok).transpose(1, 2).contiguous().view(b, -1, h, w)
            feat = F.interpolate(feat, size=(target_h, target_w), mode='bilinear', align_corners=False)
            maps.append(feat)
        return self.fuse(torch.cat(maps, dim=1))


class CNNCrossBackbone(nn.Module):
    """
    Lightweight CNN alternative to ViT/Swin cross-backbones.

    It keeps the same public signature:
        out = backbone(x_vis, ir_kv_tokens)

    Output channels equal `in_channels`, so it can directly replace the existing backbones in
    fusion_model.py where `backbone_out` is concatenated with x_vis and y_ir.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        depth: int,
        ir_token_dim: int,
        dropout: float = 0.0,
        **_: object,
    ):
        super().__init__()
        hidden = max(32, embed_dim // 4)
        mid = max(48, embed_dim // 2)
        high = max(64, embed_dim)
        num_mid_blocks = max(int(depth), 1)

        self.vis_stem = nn.Sequential(
            ConvGNAct(in_channels, hidden, 3, 1, 1),
            CNNResidualBlock(hidden),
        )
        self.ir_decoder = IRTokenPyramidDecoder(ir_token_dim=ir_token_dim, hidden=hidden)

        self.fuse0 = nn.Sequential(
            ConvGNAct(hidden * 2, hidden, 3, 1, 1),
            CNNResidualBlock(hidden),
        )
        self.down1 = CNNDownBlock(hidden, mid)
        self.mid_blocks = nn.Sequential(*[CNNResidualBlock(mid) for _ in range(num_mid_blocks)])
        self.down2 = CNNDownBlock(mid, high)
        self.bottleneck = nn.Sequential(CNNResidualBlock(high), CNNResidualBlock(high))
        self.up1 = CNNUpBlock(high, mid, mid)
        self.up0 = CNNUpBlock(mid, hidden, hidden)
        self.out = nn.Sequential(
            CNNResidualBlock(hidden),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(hidden, in_channels, 3, 1, 1),
        )

    def forward(self, x_vis: torch.Tensor, ir_kv_tokens: List[torch.Tensor]) -> torch.Tensor:
        _, _, h, w = x_vis.shape
        vis0 = self.vis_stem(x_vis)
        ir0 = self.ir_decoder(ir_kv_tokens, h, w)
        x0 = self.fuse0(torch.cat([vis0, ir0], dim=1))
        x1 = self.down1(x0)
        x1 = self.mid_blocks(x1)
        x2 = self.down2(x1)
        x2 = self.bottleneck(x2)
        x = self.up1(x2, x1)
        x = self.up0(x, x0)
        return x_vis + self.out(x)


# ============================================================
# Construction interface
# ============================================================

@dataclass
class BackboneConfig:
    name: str = 'vit'
    in_channels: int = 3
    embed_dim: int = 256
    depth: int = 6
    num_heads: int = 8
    patch_size: int = 8
    ir_token_dim: int = 256
    window_size: int = 8
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    dropout: float = 0.0
    use_checkpoint: bool = False


def build_backbone(cfg: BackboneConfig) -> nn.Module:
    name = cfg.name.lower()
    if name == 'vit':
        return ViTCrossBackbone(
            in_channels=cfg.in_channels,
            embed_dim=cfg.embed_dim,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            patch_size=cfg.patch_size,
            ir_token_dim=cfg.ir_token_dim,
            dropout=cfg.dropout,
            mlp_ratio=cfg.mlp_ratio,
        )
    if name == 'swin':
        return SwinCrossBackbone(
            in_channels=cfg.in_channels,
            embed_dim=cfg.embed_dim,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            patch_size=cfg.patch_size,
            ir_token_dim=cfg.ir_token_dim,
            window_size=cfg.window_size,
            dropout=cfg.dropout,
            mlp_ratio=cfg.mlp_ratio,
            qkv_bias=cfg.qkv_bias,
            use_checkpoint=cfg.use_checkpoint,
        )
    if name in {'cnn', 'conv'}:
        return CNNCrossBackbone(
            in_channels=cfg.in_channels,
            embed_dim=cfg.embed_dim,
            depth=cfg.depth,
            ir_token_dim=cfg.ir_token_dim,
            dropout=cfg.dropout,
        )
    raise ValueError(f'Unsupported backbone: {cfg.name}. Supported: vit, swin, cnn/conv.')


# -*- coding: utf-8 -*-

from dataclasses import dataclass
from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# (BackboneConfig, build_backbone defined above)


def _resolve_group_count(channels: int, max_groups: int = 8) -> int:
    groups = min(max_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(groups, 1)




class ConvGNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, k, s, p, bias=False),
            nn.GroupNorm(_resolve_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        gn_groups = _resolve_group_count(out_channels)
        self.conv1 = ConvGNAct(in_channels, out_channels, 3, stride, 1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.GroupNorm(gn_groups, out_channels),
        )
        self.act = nn.SiLU(inplace=True)
        if in_channels != out_channels or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.GroupNorm(gn_groups, out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + self.skip(x)
        return self.act(out)


class ContextMixBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.pre = ConvGNAct(channels, channels, 3, 1, 1)
        self.dw1 = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.dw2 = nn.Conv2d(channels, channels, 5, 1, 2, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels * 2, channels, 1, 1, 0, bias=False)
        self.norm = nn.GroupNorm(_resolve_group_count(channels), channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre(x)
        h1 = self.dw1(h)
        h2 = self.dw2(h)
        h = self.pw(torch.cat([h1, h2], dim=1))
        h = self.norm(h)
        return self.act(h + x)


def to_luma(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] == 1:
        return x
    r = x[:, 0:1]
    g = x[:, 1:2]
    b = x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def rgb_to_ycbcr(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r = x[:, 0:1]
    g = x[:, 1:2]
    b = x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y, cb, cr


def ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    cb = cb - 0.5
    cr = cr - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.cat([r, g, b], dim=1)


def minmax_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    b = x.shape[0]
    flat = x.view(b, -1)
    mn = flat.min(dim=1)[0].view(b, 1, 1, 1)
    mx = flat.max(dim=1)[0].view(b, 1, 1, 1)
    return (x - mn) / (mx - mn + eps)


def _pad_to_multiple(x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    if multiple <= 1:
        return x, (0, 0)
    h, w = x.shape[-2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    return F.pad(x, (0, pad_w, 0, pad_h), mode='reflect'), (pad_h, pad_w)


def _unpad(x: torch.Tensor, pad_hw: Tuple[int, int]) -> torch.Tensor:
    pad_h, pad_w = pad_hw
    if pad_h > 0:
        x = x[..., :-pad_h, :]
    if pad_w > 0:
        x = x[..., :, :-pad_w]
    return x


class IREncoder(nn.Module):
    def __init__(self, in_channels: int = 1, base_dim: int = 32, token_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            ConvGNAct(in_channels, base_dim, 3, 1, 1),
            ConvGNAct(base_dim, base_dim, 3, 1, 1),
        )
        self.stage1 = ResidualConvBlock(base_dim, base_dim * 2, stride=2)
        self.stage2 = ResidualConvBlock(base_dim * 2, base_dim * 4, stride=2)
        self.stage3 = ResidualConvBlock(base_dim * 4, base_dim * 8, stride=2)
        self.stage4 = ResidualConvBlock(base_dim * 8, base_dim * 8, stride=2)

        self.proj1 = nn.Conv2d(base_dim * 2, token_dim, 1)
        self.proj2 = nn.Conv2d(base_dim * 4, token_dim, 1)
        self.proj3 = nn.Conv2d(base_dim * 8, token_dim, 1)
        self.proj4 = nn.Conv2d(base_dim * 8, token_dim, 1)

    @staticmethod
    def _to_tokens(feat: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        feat = proj(feat)
        return feat.flatten(2).transpose(1, 2)

    def forward(self, x_ir: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        x = self.stem(x_ir)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        kv_tokens = [
            self._to_tokens(f1, self.proj1),
            self._to_tokens(f2, self.proj2),
            self._to_tokens(f3, self.proj3),
            self._to_tokens(f4, self.proj4),
        ]
        return kv_tokens, [f1, f2, f3, f4]


@dataclass
class FusionModelConfig:
    # backbone
    vis_channels: int = 3
    ir_channels: int = 1
    ir_base_dim: int = 32
    ir_token_dim: int = 256
    backbone_name: str = 'swin'
    embed_dim: int = 256
    depth: int = 6
    num_heads: int = 8
    patch_size: int = 8
    window_size: int = 8
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    dropout: float = 0.0
    use_checkpoint: bool = False

    prior_temperature: float = 8.0
    detail_scale: float = 0.10

    output_clamp: bool = False


class FusionModel(nn.Module):
    def __init__(self, cfg: FusionModelConfig | None = None):
        super().__init__()
        self.cfg = FusionModelConfig() if cfg is None else cfg
        cfg = self.cfg

        self.ir_encoder = IREncoder(
            in_channels=cfg.ir_channels,
            base_dim=cfg.ir_base_dim,
            token_dim=cfg.ir_token_dim,
        )
        self.backbone = build_backbone(
            BackboneConfig(
                name=cfg.backbone_name,
                in_channels=cfg.vis_channels,
                embed_dim=cfg.embed_dim,
                depth=cfg.depth,
                num_heads=cfg.num_heads,
                patch_size=cfg.patch_size,
                ir_token_dim=cfg.ir_token_dim,
                window_size=cfg.window_size,
                mlp_ratio=cfg.mlp_ratio,
                qkv_bias=cfg.qkv_bias,
                dropout=cfg.dropout,
                use_checkpoint=cfg.use_checkpoint,
            )
        )

        hidden = max(32, cfg.embed_dim // 4)
        head_in_ch = cfg.vis_channels * 2 + 1
        self.head_stem = nn.Sequential(
            ConvGNAct(head_in_ch, hidden, 3, 1, 1),
            ConvGNAct(hidden, hidden, 3, 1, 1),
        )

        # Stage P: positive infrared proposal posterior and conditional gain.
        self.proposal_eta_head = nn.Conv2d(hidden, 1, 3, 1, 1)
        self.proposal_gain_head = nn.Conv2d(hidden, 1, 3, 1, 1)

        # Stage C: visible-context update likelihood ratio and context heads.
        self.context_eta_head = nn.Sequential(
            ConvGNAct(hidden + 6, hidden, 3, 1, 1),
            ContextMixBlock(hidden),
            nn.Conv2d(hidden, 1, 3, 1, 1),
        )
        self.context_value_head = nn.Sequential(
            ConvGNAct(hidden + 6, hidden, 3, 1, 1),
            ContextMixBlock(hidden),
            nn.Conv2d(hidden, 1, 3, 1, 1),
        )
        self.context_residual_head = nn.Sequential(
            ConvGNAct(hidden + 7, hidden, 3, 1, 1),
            ContextMixBlock(hidden),
            ContextMixBlock(hidden),
            nn.Conv2d(hidden, 1, 3, 1, 1),
        )

        # Stage D: infrared detail rendering likelihood ratio and residual head.
        self.detail_eta_head = nn.Sequential(
            ConvGNAct(hidden + 7, hidden, 3, 1, 1),
            ContextMixBlock(hidden),
            nn.Conv2d(hidden, 1, 3, 1, 1),
        )
        self.detail_residual_head = nn.Sequential(
            ConvGNAct(hidden + 7, hidden, 3, 1, 1),
            ContextMixBlock(hidden),
            nn.Conv2d(hidden, 1, 3, 1, 1),
        )

        sobel_x = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x, persistent=False)
        self.register_buffer('sobel_y', sobel_y, persistent=False)

    @staticmethod
    def _safe_logit(p: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        p = p.float().clamp(eps, 1.0 - eps)
        return torch.logit(p)

    @staticmethod
    def _bayes_posterior(prior: torch.Tensor, eta: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        """
        Strict binary Bayes posterior:
            q = sigmoid(logit(prior) + eta)

        where eta is the log-likelihood ratio:
            eta = log p(O | z=1, P) / p(O | z=0, P)
        """
        return torch.sigmoid(FusionModel._safe_logit(prior, eps=eps) + eta.float())

    def _infrared_evidence_prior(self, x_ir: torch.Tensor) -> torch.Tensor:
        y_ir = to_luma(x_ir)
        ir_norm = minmax_norm(y_ir)
        return torch.sigmoid(self.cfg.prior_temperature * (ir_norm - 0.5))

    def compose_rgb(self, x_vis: torch.Tensor, y_hat: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        if x_vis.shape[1] == 1:
            out = y_hat
        else:
            _, cb, cr = rgb_to_ycbcr(x_vis)
            out = ycbcr_to_rgb(y_hat, cb, cr)
        return out.clamp(0.0, 1.0) if clamp else out

    def _gradient_mag(self, x: torch.Tensor) -> torch.Tensor:
        x = to_luma(x)
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    @staticmethod
    def _visible_failure_prior(y_vis: torch.Tensor) -> torch.Tensor:
        return (1.0 - 4.0 * y_vis * (1.0 - y_vis)).clamp(0.0, 1.0)

    @staticmethod
    def _band_pass(x: torch.Tensor, k_small: int = 3, k_large: int = 9) -> torch.Tensor:
        low_small = F.avg_pool2d(x, kernel_size=k_small, stride=1, padding=k_small // 2)
        low_large = F.avg_pool2d(x, kernel_size=k_large, stride=1, padding=k_large // 2)
        return low_small - low_large

    @staticmethod
    def _local_std(x: torch.Tensor, k: int = 5) -> torch.Tensor:
        mu = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
        mu2 = F.avg_pool2d(x * x, kernel_size=k, stride=1, padding=k // 2)
        return torch.sqrt((mu2 - mu * mu).clamp_min(1e-6))

    def forward(
        self,
        x_vis: torch.Tensor,
        x_ir: torch.Tensor,
        return_rgb: bool = False,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        pad_multiple = max(1, int(self.cfg.patch_size))
        x_vis_pad, pad_hw = _pad_to_multiple(x_vis, pad_multiple)
        x_ir_pad, _ = _pad_to_multiple(x_ir, pad_multiple)

        ir_tokens, _ = self.ir_encoder(x_ir_pad)
        backbone_out = self.backbone(x_vis_pad, ir_tokens)

        y_ir = to_luma(x_ir_pad)
        y_vis = to_luma(x_vis_pad)
        pi_p = self._infrared_evidence_prior(x_ir_pad)
        pi_c = self._visible_failure_prior(y_vis)
        s_v = minmax_norm(self._gradient_mag(y_vis))
        s_r_edge = minmax_norm(self._gradient_mag(y_ir))
        s_r_band = minmax_norm(self._local_std(self._band_pass(y_ir, 3, 9).abs(), k=5))
        s_r = torch.maximum(s_r_edge, s_r_band)
        pi_d = s_r / (s_r + s_v + 1e-6)

        anchor_luma = y_vis
        render_vis = x_vis_pad
        head_feat = torch.cat([backbone_out, render_vis, y_ir], dim=1)
        head_feat = self.head_stem(head_feat)

        # ------------------------------------------------------------------
        # Stage P: positive infrared proposal.
        # pi_p is the infrared evidence prior. eta_p is the learned
        # log-likelihood ratio. q_p is the strict binary Bayes posterior.
        # The visible luminance margin controls how much positive correction
        # can be rendered after the posterior decision; it is not another prior.
        # ------------------------------------------------------------------
        visible_margin = (1.0 - anchor_luma).clamp(0.0, 1.0)
        eta_p = self.proposal_eta_head(head_feat)
        q_p = self._bayes_posterior(pi_p, eta_p)

        gain_p = torch.sigmoid(self.proposal_gain_head(head_feat))
        delta_p = q_p * visible_margin * gain_p
        y_p = anchor_luma + delta_p

        # ------------------------------------------------------------------
        # Stage C: visible-context update.
        # pi_c is the exposure-failure prior. eta_c is the learned
        # log-likelihood ratio. q_c is the posterior context-update weight.
        # ------------------------------------------------------------------
        context_feat = torch.cat(
            [head_feat, y_vis, y_ir, pi_p, pi_c, s_v, s_r_band],
            dim=1,
        )
        eta_c = self.context_eta_head(context_feat)
        q_c = self._bayes_posterior(pi_c, eta_c)

        context_logits = self.context_value_head(context_feat)
        ctx_feat = torch.cat(
            [head_feat, y_vis, y_ir, pi_p, pi_c, s_v, s_r_band, y_p],
            dim=1,
        )
        r_c = torch.tanh(self.context_residual_head(ctx_feat))
        y_ctx = torch.sigmoid(context_logits + r_c)
        y_c = (1.0 - q_c) * y_p + q_c * y_ctx

        # ------------------------------------------------------------------
        # Stage D: infrared detail rendering.
        # pi_d is the structure-competition prior. eta_d is the learned
        # log-likelihood ratio. q_d is the posterior detail-rendering weight.
        # ------------------------------------------------------------------
        detail_route_feat = torch.cat(
            [head_feat, y_vis, y_ir, pi_p, s_v, s_r_edge, s_r_band, y_c],
            dim=1,
        )
        eta_d = self.detail_eta_head(detail_route_feat)
        q_d = self._bayes_posterior(pi_d, eta_d)

        detail_feat = torch.cat(
            [head_feat, y_vis, y_ir, pi_p, s_v, s_r_edge, s_r_band, y_ctx],
            dim=1,
        )
        d_r_raw = torch.tanh(self.detail_residual_head(detail_feat))
        d_r = self._band_pass(d_r_raw, k_small=3, k_large=9) * self.cfg.detail_scale
        y_hat = y_c + q_d * d_r

        if self.cfg.output_clamp:
            y_hat = y_hat.clamp(0.0, 1.0)

        y_hat = _unpad(y_hat, pad_hw)
        if return_rgb:
            out = self.compose_rgb(x_vis, y_hat, clamp=True)
        else:
            out = y_hat

        if not return_aux:
            return out

        aux = {
            # inputs and physical cues
            'y_vis': _unpad(y_vis, pad_hw),
            'y_ir': _unpad(y_ir, pad_hw),
            's_v': _unpad(s_v, pad_hw),
            's_r_edge': _unpad(s_r_edge, pad_hw),
            's_r_band': _unpad(s_r_band, pad_hw),
            's_r': _unpad(s_r, pad_hw),

            # Stage P: prior, likelihood ratio, posterior, residuals, output
            'pi_p': _unpad(pi_p, pad_hw),
            'eta_p': _unpad(eta_p, pad_hw),
            'q_p': _unpad(q_p, pad_hw),
            'visible_margin': _unpad(visible_margin, pad_hw),
            'gain_p': _unpad(gain_p, pad_hw),
            'delta_p': _unpad(delta_p, pad_hw),
            'y_p': _unpad(y_p, pad_hw),

            # Stage C: prior, likelihood ratio, posterior, context output
            'pi_c': _unpad(pi_c, pad_hw),
            'eta_c': _unpad(eta_c, pad_hw),
            'q_c': _unpad(q_c, pad_hw),
            'context_logits': _unpad(context_logits, pad_hw),
            'r_c': _unpad(r_c, pad_hw),
            'y_ctx': _unpad(y_ctx, pad_hw),
            'y_c': _unpad(y_c, pad_hw),

            # Stage D: prior, likelihood ratio, posterior, residual, output
            'pi_d': _unpad(pi_d, pad_hw),
            'eta_d': _unpad(eta_d, pad_hw),
            'q_d': _unpad(q_d, pad_hw),
            'd_r': _unpad(d_r, pad_hw),
            'y_hat': y_hat.detach(),
        }
        return out, aux


def build_model(cfg: FusionModelConfig | None = None) -> FusionModel:
    return FusionModel(FusionModelConfig() if cfg is None else cfg)



def tao_mang():
    """Cấu hình chuẩn theo configs/train_config.yaml của tác giả (4.60M tham số, 0% pretrained)."""
    cfg = FusionModelConfig(
        vis_channels=3, ir_channels=1, ir_base_dim=24, ir_token_dim=192,
        backbone_name='swin', embed_dim=192, depth=4, num_heads=8,
        patch_size=8, window_size=8, mlp_ratio=4.0, qkv_bias=True,
        dropout=0.0, use_checkpoint=False, prior_temperature=6.0,
        detail_scale=0.1, output_clamp=False,
    )
    return build_model(cfg)


def mo(trong_so, may):
    """Mở mạng đã huấn luyện. Trả về (mạng, hàm ghép): trả về ảnh ghép xám (0-1) để chấm đúng độ sáng."""
    from data import vao
    net = tao_mang()
    c = torch.load(trong_so, map_location='cpu', weights_only=True)
    net.load_state_dict(c['model'] if 'model' in c else c)
    net.to(may).eval()

    def f(rgb, ir):
        vi, ir_t = vao(rgb, may), vao(ir, may)
        vi_pad, pad_hw = _pad_to_multiple(vi, 32)
        ir_pad, _ = _pad_to_multiple(ir_t, 32)
        y_hat = net(vi_pad, ir_pad, return_rgb=False, return_aux=False)
        y_hat = _unpad(y_hat, pad_hw).clamp(0.0, 1.0)
        return y_hat[0, 0]

    return net, f
