# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def to_luma(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] == 1:
        return x
    if x.shape[1] == 3:
        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]
        return 0.299 * r + 0.587 * g + 0.114 * b
    return x.mean(dim=1, keepdim=True)


class SobelGrad(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        ky = torch.tensor(
            [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer('kx', kx, persistent=False)
        self.register_buffer('ky', ky, persistent=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = to_luma(x)
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return gx, gy


@dataclass
class FusionLossWeights:
    # Stage-consistent objective weights.
    lambda_prop: float = 8.0
    lambda_ctx: float = 0.10
    lambda_str: float = 20.0
    lambda_ctx_keep: float = 0.25


class LossCalculator(nn.Module):
    log_names = (
        'loss_total',
        'loss_prop',
        'loss_ctx',
        'loss_ctx_fit',
        'loss_ctx_keep',
        'loss_str',
        'mask_ratio',
        'q_c_mean',
        'pi_c_mean',
    )

    def __init__(self, weights: Optional[FusionLossWeights] = None):
        super().__init__()
        self.weights = FusionLossWeights() if weights is None else weights
        self.grad = SobelGrad()

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        mask = mask.to(dtype=x.dtype)
        return (x * mask).sum() / (mask.sum() + eps)

    @staticmethod
    def _visible_failure_prior(y_vis: torch.Tensor) -> torch.Tensor:
        return (1.0 - 4.0 * y_vis * (1.0 - y_vis)).clamp(0.0, 1.0)

    @staticmethod
    def _otsu_threshold(single_img: torch.Tensor, bins: int = 256) -> torch.Tensor:
        img = single_img.detach().float().clamp(0.0, 1.0)
        hist = torch.histc(img, bins=bins, min=0.0, max=1.0)
        hist = hist / torch.clamp(hist.sum(), min=1e-6)
        omega = torch.cumsum(hist, dim=0)
        centers = torch.linspace(0.0, 1.0, steps=bins, device=img.device)
        mu = torch.cumsum(hist * centers, dim=0)
        mu_t = mu[-1]
        sigma = (mu_t * omega - mu) ** 2 / torch.clamp(omega * (1.0 - omega), min=1e-6)
        return centers[torch.argmax(sigma)]

    def build_saliency_mask(self, x_ir: torch.Tensor) -> torch.Tensor:
        y_ir = to_luma(x_ir)
        masks = []
        for i in range(y_ir.shape[0]):
            thr = self._otsu_threshold(y_ir[i, 0])
            masks.append((y_ir[i:i + 1] >= thr).float())
        mask = torch.cat(masks, dim=0)
        return F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)

    def final_structure_loss(self, x_hat: torch.Tensor, x_vis: torch.Tensor, x_ir: torch.Tensor) -> torch.Tensor:
        gx_hat, gy_hat = self.grad(x_hat)
        gx_vis, gy_vis = self.grad(x_vis)
        gx_ir, gy_ir = self.grad(x_ir)
        target_x = torch.maximum(gx_vis.abs(), gx_ir.abs())
        target_y = torch.maximum(gy_vis.abs(), gy_ir.abs())
        return F.l1_loss(gx_hat.abs(), target_x) + F.l1_loss(gy_hat.abs(), target_y)

    def proposal_recall_loss(
        self,
        y_p: torch.Tensor,
        x_vis: torch.Tensor,
        x_ir: torch.Tensor,
        mask: torch.Tensor,
        pi_c: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Stage P: one-sided evidence preservation.
        It supervises y_p only, so possible infrared evidence is retained before
        the later posterior stages decide whether it should affect final rendering.
        """
        y_pred = to_luma(y_p)
        y_vis = to_luma(x_vis)
        y_ir = to_luma(x_ir)

        with torch.no_grad():
            p_fail = self._visible_failure_prior(y_vis) if pi_c is None else pi_c.detach().clamp(0.0, 1.0)
            relax = p_fail * p_fail
            y_vis_eff = y_vis - relax * torch.relu(y_vis - y_ir)
            target = torch.maximum(y_vis_eff, y_ir)
        return self._masked_mean(F.relu(target - y_pred), mask)

    def context_posterior_loss(
        self,
        q_c: torch.Tensor,
        pi_c: torch.Tensor,
        s_r: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Stage C: weak posterior calibration.
        The detached target encourages context updates where visible failure and
        infrared structure coexist, while the keep term suppresses unnecessary
        updates in reliable visible regions.
        """
        pi_c_det = pi_c.detach().clamp(0.0, 1.0)
        target = (pi_c_det * s_r.detach().clamp(0.0, 1.0)).clamp(0.0, 1.0)
        fit = F.l1_loss(q_c, target)
        keep = ((1.0 - pi_c_det) * q_c).abs().mean()
        loss = fit + self.weights.lambda_ctx_keep * keep
        return loss, fit, keep

    def generator_total_loss(
        self,
        x_hat: torch.Tensor,
        x_vis: torch.Tensor,
        x_ir: torch.Tensor,
        aux: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        if aux is None:
            raise ValueError('LossCalculator requires aux outputs from the model.')
        w = self.weights
        mask = self.build_saliency_mask(x_ir)

        y_p = aux['y_p']
        q_c = aux['q_c']
        pi_c = aux['pi_c']
        s_r = aux['s_r']

        loss_prop = self.proposal_recall_loss(y_p, x_vis, x_ir, mask=mask, pi_c=pi_c)
        loss_ctx, loss_ctx_fit, loss_ctx_keep = self.context_posterior_loss(q_c, pi_c, s_r)
        loss_str = self.final_structure_loss(x_hat, x_vis, x_ir)

        total = w.lambda_prop * loss_prop + w.lambda_ctx * loss_ctx + w.lambda_str * loss_str
        logs = {
            'loss_total': total.detach(),
            'loss_prop': loss_prop.detach(),
            'loss_ctx': loss_ctx.detach(),
            'loss_ctx_fit': loss_ctx_fit.detach(),
            'loss_ctx_keep': loss_ctx_keep.detach(),
            'loss_str': loss_str.detach(),
            'mask_ratio': mask.mean().detach(),
            'q_c_mean': q_c.detach().mean(),
            'pi_c_mean': pi_c.detach().mean(),
        }
        return total, logs, mask
