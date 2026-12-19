# -*- coding: utf-8 -*-
"""Hàm mất mát MODULE (NeurIPS 2026), giữ nguyên công thức từ Meskend/MODULE (myloss.py + metric.py),
đã sửa dùng register_buffer (chạy được cả CPU lẫn GPU, không cấp phát lại kernel mỗi bước)."""
from math import exp
import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size
        w1d = torch.tensor([exp(-((i - window_size // 2) ** 2) / (2 * 1.5 ** 2)) for i in range(window_size)])
        w1d = (w1d / w1d.sum()).unsqueeze(1)
        w2d = w1d.mm(w1d.t()).float().unsqueeze(0).unsqueeze(0)
        self.register_buffer('w1', w2d.contiguous())
        self.register_buffer('w3', w2d.expand(3, 1, window_size, window_size).contiguous())

    def forward(self, im1, im2):
        c = im1.size(1)
        w = self.w1 if c == 1 else self.w3
        pad = self.window_size // 2
        mu1 = F.conv2d(im1, w, padding=pad, groups=c)
        mu2 = F.conv2d(im2, w, padding=pad, groups=c)
        mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
        s1 = F.conv2d(im1 * im1, w, padding=pad, groups=c) - mu1_sq
        s2 = F.conv2d(im2 * im2, w, padding=pad, groups=c) - mu2_sq
        s12 = F.conv2d(im1 * im2, w, padding=pad, groups=c) - mu1_mu2
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim = ((2 * mu1_mu2 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
        return 1.0 - ssim.mean()


class IntensityLoss(nn.Module):
    def forward(self, fused, ir, vis):
        gv = torch.mean(vis, dim=1, keepdim=True)
        gi = torch.mean(ir, dim=1, keepdim=True)
        mask = (gi > gv).float()
        return F.l1_loss(mask * ir + (1.0 - mask) * vis, fused)


class GradLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sx', sx)
        self.register_buffer('sy', sy)

    @staticmethod
    def _gray(x):
        if x.size(1) == 1:
            return x
        return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])

    def _grad(self, x):
        x = F.pad(self._gray(x), (1, 1, 1, 1), mode='replicate')
        return F.conv2d(x, self.sx).abs() + F.conv2d(x, self.sy).abs()

    def forward(self, fused, ir, vis):
        return F.l1_loss(torch.max(self._grad(vis), self._grad(ir)), self._grad(fused))


class ColorLoss(nn.Module):
    @staticmethod
    def _cbcr(x):
        r, g, b = x[:, 0], x[:, 1], x[:, 2]
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
        return cb, cr

    def forward(self, fused, vis):
        cb_v, cr_v = self._cbcr(vis)
        cb_f, cr_f = self._cbcr(fused)
        return F.l1_loss(cb_v, cb_f) + F.l1_loss(cr_v, cr_f)


class MODULELoss(nn.Module):
    """Đúng hệ số và cấu trúc hàm mất mát trong mymodel.py của tác giả MODULE."""
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.l_int = IntensityLoss()
        self.l_grad = GradLoss()
        self.l_col = ColorLoss()
        self.l_ssim = SSIMLoss()

    def forward(self, stages, high_ir, high_vi):
        zi_loss, zv_loss, total_fusion = 0.0, 0.0, 0.0
        high_ir_3 = high_ir.repeat(1, 3, 1, 1)
        for t, zi_prev, zv_prev, gixf, gvxf, ui, uv, zi, zv, xf in stages:
            w_g = 0.1 + 0.1 * t
            w_b = 0.1 + 0.1 * t
            proj_gi = w_g * self.l1(gixf, zi_prev)
            proj_gv = w_g * self.l1(gvxf, zv_prev)
            prox_ui = self.l1(ui, zi)
            prox_uv = self.l1(uv, zv)
            fid_zi = self.l1(zi, high_ir)
            fid_zv = self.l1(zv, high_vi)

            zi_loss = zi_loss + prox_ui * w_g + proj_gi + fid_zi * 2.0 * w_b
            zv_loss = zv_loss + prox_uv * w_g + proj_gv + fid_zv * 2.0 * w_b + 2.0 * w_b * self.l_col(zv, high_vi)

            f_stage = (
                6.0 * self.l_int(xf, high_ir, high_vi)
                + 7.0 * self.l_grad(xf, high_ir, high_vi)
                + 12.0 * self.l_col(xf, high_vi)
                + 4.0 * self.l_ssim(xf, high_ir_3)
                + 4.0 * self.l_ssim(xf, high_vi)
            )
            total_fusion = total_fusion + f_stage * (0.2 * t)

        # Final stage restoration loss
        zi_last, zv_last = stages[-1][7], stages[-1][8]
        ih_loss = 4.0 * self.l1(zi_last, high_ir) + 4.0 * self.l_ssim(zi_last, high_ir)
        vh_loss = 5.0 * self.l1(zv_last, high_vi) + 5.0 * self.l_ssim(zv_last, high_vi) + 12.0 * self.l_col(zv_last, high_vi)
        return zi_loss + zv_loss + total_fusion + ih_loss + vh_loss
