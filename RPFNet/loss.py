"""Sai số của RPFNet: giống cấu trúc hai ảnh, làm nổi vùng nóng, và tách đúng phần của từng ảnh trong miền tần số."""
import kornia
import torch
import torch.nn as nn
import torch.nn.functional as F

SSIMLoss = kornia.losses.SSIMLoss(3, reduction='mean')


def M_v(IR, VIS):
    """
    Generate an adaptive mask based on IR and VIS inputs
    """
    # Calculate basic saliency features
    ir_mean = torch.mean(IR)
    ir_std = torch.std(IR)

    diff = IR - VIS
    diff_mean = torch.mean(diff)
    diff_std = torch.std(diff)

    # Adaptive weight calculation based on saliency
    diff_saliency = torch.sigmoid((diff - diff_mean) / diff_std)
    ir_saliency = torch.sigmoid((IR - ir_mean) / ir_std)

    # Enhanced interaction
    enhanced_saliency = (ir_saliency * (1 + diff_saliency) + diff_saliency * (1 + ir_saliency)) / 2

    # Adaptive threshold
    saliency_mean = torch.mean(enhanced_saliency)
    saliency_std = torch.std(enhanced_saliency)
    adaptive_thresh = saliency_mean + saliency_std

    # Final mask generation
    final_mask = (enhanced_saliency > adaptive_thresh).float()

    return final_mask


class IVIFLoss(nn.Module):
    """
    Infrared-Visible Image Fusion Loss
    """

    def __init__(self, lambda1=1.0, lambda2=1, lambda3=0.5, device='cuda'):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3

        self.sobel_x = nn.Parameter(torch.Tensor([[1, 0, -1],
                                                  [2, 0, -2],
                                                  [1, 0, -1]]).view(1, 1, 3, 3).to(device),
                                    requires_grad=False)
        self.sobel_y = nn.Parameter(torch.Tensor([[1, 2, 1],
                                                  [0, 0, 0],
                                                  [-1, -2, -1]]).view(1, 1, 3, 3).to(device),
                                    requires_grad=False)

    def forward(self, Fused, IR, VIS):
        # Texture enhancement loss (gradient alignment with VIS)
        texture_loss = SSIMLoss(Fused, VIS) + SSIMLoss(Fused, IR)

        # Total loss
        total_loss = self.lambda2 * texture_loss

        return total_loss


class SaliencySelfsupervisedLoss(nn.Module):
    """
    Self-supervised loss for saliency maps
    """

    def __init__(self, device='cuda'):
        super().__init__()
        # Sobel operators
        self.sobel_x = nn.Parameter(torch.Tensor([[1, 0, -1],
                                                  [2, 0, -2],
                                                  [1, 0, -1]]).view(1, 1, 3, 3).to(device),
                                    requires_grad=False)
        self.sobel_y = nn.Parameter(torch.Tensor([[1, 2, 1],
                                                  [0, 0, 0],
                                                  [-1, -2, -1]]).view(1, 1, 3, 3).to(device),
                                    requires_grad=False)

    def structure_consistency(self, M, IR):
        """Structure consistency loss: M gradient should correlate with IR gradient"""
        # Calculate M gradient
        m_grad_x = F.conv2d(M, self.sobel_x, padding=1)
        m_grad_y = F.conv2d(M, self.sobel_y, padding=1)
        m_grad = torch.sqrt(m_grad_x.pow(2) + m_grad_y.pow(2) + 1e-6)

        # Calculate IR gradient
        ir_grad_x = F.conv2d(IR, self.sobel_x, padding=1)
        ir_grad_y = F.conv2d(IR, self.sobel_y, padding=1)
        ir_grad = torch.sqrt(ir_grad_x.pow(2) + ir_grad_y.pow(2) + 1e-6)

        # Calculate structure consistency
        norm_m = m_grad / (torch.max(m_grad) + 1e-6)
        norm_ir = ir_grad / (torch.max(ir_grad) + 1e-6)
        struct_loss = F.mse_loss(norm_m, norm_ir)

        return struct_loss

    def region_saliency(self, M, IR):
        """Region saliency loss: high temperature regions should have higher M values"""
        # Get mask for high temperature regions in IR
        temp_thresh = torch.mean(IR) + torch.std(IR)
        temp_mask = (IR > temp_thresh).float()

        # Calculate M activation level in high temperature regions
        region_loss = -torch.mean(M * temp_mask)  # Negative sign to encourage higher M values
        return region_loss

    def texture_guidance(self, M, VIS):
        """Texture guidance loss: texture-rich regions should get more attention"""
        # Calculate VIS texture complexity
        vis_grad_x = F.conv2d(VIS, self.sobel_x, padding=1)
        vis_grad_y = F.conv2d(VIS, self.sobel_y, padding=1)
        texture_map = torch.sqrt(vis_grad_x.pow(2) + vis_grad_y.pow(2) + 1e-6)
        texture_mask = (texture_map > torch.mean(texture_map)).float()

        # M should have stronger response in texture-rich regions
        texture_loss = -torch.mean(M * texture_mask)
        return texture_loss

    def forward(self, M, IR, VIS):
        # 1. Structure consistency constraint
        struct_loss = self.structure_consistency(M, IR)

        # 2. Region saliency constraint
        region_loss = self.region_saliency(M, IR)

        # 3. Texture guidance constraint
        texture_loss = self.texture_guidance(M, VIS)

        # Weighted sum with adjustable weights
        total_loss = struct_loss + 1 * region_loss + 0.3 * texture_loss

        return total_loss


class FCR(nn.Module):
    """
    Frequency Contrastive Regularization
    """

    def __init__(self, ablation=False):
        super(FCR, self).__init__()
        self.l1 = nn.L1Loss()
        self.multi_n_num = 2

    def forward(self, mask, a, IR, VIS):
        a_fft = torch.fft.fft2(a * mask)
        a1_fft = torch.fft.fft2(a * (1 - mask))
        p1_fft = torch.fft.fft2(IR * mask)
        p2_fft = torch.fft.fft2(VIS * (1 - mask))
        n1_fft = torch.fft.fft2(IR * (1 - mask))
        n2_fft = torch.fft.fft2(VIS * mask)

        loss = (F.l1_loss(a_fft, p1_fft) + F.l1_loss(a1_fft, p2_fft)) / \
               (F.l1_loss(a_fft, n1_fft) + F.l1_loss(a_fft, n2_fft) +
                F.l1_loss(a1_fft, n1_fft) + F.l1_loss(a1_fft, n2_fft) + 1e-10)
        return loss

