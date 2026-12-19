"""Sai số của DSPFusion: sáng, nét, màu giống ảnh sạch, và gom các ảnh hỏng cùng kiểu lại gần nhau."""
from math import exp
import torch
import torch.nn as nn
import torch.nn.functional as F
from info_nce import InfoNCE


class Contrastive_loss(nn.Module):
    def __init__(self, model=None):
        super(Contrastive_loss, self).__init__()
        self.loss_InfoNCE = InfoNCE(negative_mode='paired')
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, anchor_A, anchor_B, pos_A, pos_B, neg):
        anchor_A = F.normalize(anchor_A, dim=-1)
        anchor_B = F.normalize(anchor_B, dim=-1)

        pos_A = [F.normalize(pos, dim=-1) for pos in pos_A]
        pos_B = [F.normalize(pos, dim=-1) for pos in pos_B]
        neg = [F.normalize(neg.unsqueeze(1), dim=-1) for neg in neg] ## [batch_size, num_negative, embedding_size]
        # pos_A = torch.cat(pos_A, dim=1)
        # pos_B = torch.cat(pos_B, dim=1)
        # neg_A = [*neg, anchor_B.unsqueeze(1)]
        neg_A = torch.cat([*neg, anchor_B.unsqueeze(1)], dim=1)
        neg_B = torch.cat([*neg, anchor_A.unsqueeze(1)], dim=1)
        contrastive_loss = 0
        for A_pos, B_pos in zip(pos_A, pos_B):
            contrastive_loss += self.loss_InfoNCE(anchor_A, A_pos, neg_A) + self.loss_InfoNCE(anchor_B, B_pos, neg_B)
        return contrastive_loss


class fusion_loss(nn.Module):
    def __init__(self):
        super(fusion_loss, self).__init__()
        self.loss_func_ssim = L_SSIM(window_size=13)
        self.loss_func_Grad = GradientMaxLoss()
        self.loss_func_Max = L_Intensity_Max_RGB()
        self.loss_func_Consist = L_Intensity_Consist()
        self.loss_func_color = L_color()
    ## img_fusion, img_A, img_B
    ## max_ratio=15, consist_ratio=1, ssim_ir_ratio=1, ssim_ratio=2, ir_compose=1, color_ratio=30, text_ratio=10, max_mode="l1", consist_mode="l1", regular=False for Normal situation

    def forward(self, image_fused, image_infrared, image_visible, max_ratio=15, consist_ratio=1, ssim_ir_ratio=1, ssim_ratio=2, ir_compose=1, color_ratio=20, text_ratio=10, max_mode="l1", consist_mode="l1", regular=False):
        image_visible_gray = self.rgb2gray(image_visible)
        image_infrared_gray = self.rgb2gray(image_infrared)
        image_fused_gray = self.rgb2gray(image_fused)
        loss_ssim = ssim_ratio * (self.loss_func_ssim(image_visible, image_fused) + ssim_ir_ratio * self.loss_func_ssim(image_infrared_gray, image_fused_gray))
        loss_max = max_ratio * self.loss_func_Max(image_visible, image_infrared, image_fused, max_mode)
        loss_consist = consist_ratio * self.loss_func_Consist(image_visible_gray, image_infrared_gray, image_fused_gray, ir_compose, consist_mode)
        loss_color = color_ratio * self.loss_func_color(image_visible, image_fused)
        loss_text = text_ratio * self.loss_func_Grad(image_visible_gray, image_infrared_gray, image_fused_gray, regular)
        total_loss = loss_ssim + loss_max + loss_consist + loss_color + loss_text

        loss = {
            'loss_intensity_max' : loss_max,
            'loss_color' : loss_color,
            'loss_grad' : loss_text,
            'loss_intensity_consist' : loss_consist,
            'loss_ssim' : loss_ssim,
            'loss_fusion' : total_loss
        }
        img = {
            'grad_A' : image_infrared[:, :1, ::],
            'grad_B' : image_infrared[:, :1, ::],
            'grad_max': image_infrared[:, :1, ::],
            'grad_f' : image_infrared[:, :1, ::],
            'contra_A' : image_infrared[:, :1, ::],
            'contra_B' : image_infrared[:, :1, ::],
            'contra_max': image_infrared[:, :1, ::],
            'contra_f' : image_infrared[:, :1, ::],
        }
        return loss, img
        # return total_loss, loss_ssim + loss_color, loss_max, loss_consist, loss_text

    def rgb2gray(self, image):
        b, c, h, w = image.size()
        if c == 1:
            return image
        image_gray = 0.299 * image[:, 0, :, :] + 0.587 * image[:, 1, :, :] + 0.114 * image[:, 2, :, :]
        image_gray = image_gray.unsqueeze(dim=1)
        return image_gray


class L_color(nn.Module):
    def __init__(self):
        super(L_color, self).__init__()

    def forward(self, image_visible, image_fused):
        # Convert RGB images to YCbCr
        ycbcr_visible = self.rgb_to_ycbcr(image_visible)
        ycbcr_fused = self.rgb_to_ycbcr(image_fused)

        # Extract CbCr channels
        cb_visible = ycbcr_visible[:, 1, :, :]
        cr_visible = ycbcr_visible[:, 2, :, :]
        cb_fused = ycbcr_fused[:, 1, :, :]
        cr_fused = ycbcr_fused[:, 2, :, :]

        # Compute L1 loss on Cb and Cr channels
        loss_cb = F.l1_loss(cb_visible, cb_fused)
        loss_cr = F.l1_loss(cr_visible, cr_fused)

        # Total color loss
        loss_color = loss_cb + loss_cr

        return loss_color

    def rgb_to_ycbcr(self, image):
        r = image[:, 0, :, :]
        g = image[:, 1, :, :]
        b = image[:, 2, :, :]

        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b

        ycbcr_image = torch.stack((y, cb, cr), dim=1)

        return ycbcr_image


class L_Intensity_Max_RGB(nn.Module):
    def __init__(self):
        super(L_Intensity_Max_RGB, self).__init__()

    def forward(self, image_visible, image_infrared, image_fused, max_mode="l1"):
        # Convert both visible and infrared images to grayscale
        gray_visible = torch.mean(image_visible, dim=1, keepdim=True)
        gray_infrared = torch.mean(image_infrared, dim=1, keepdim=True)

        # Create a mask based on grayscale intensity comparison
        mask = (gray_infrared > gray_visible).float()

        # Weighted combination of pixel values
        fused_image = mask * image_infrared + (1 - mask) * image_visible

        # Calculate L1 loss between the fused image and the target image
        if max_mode == "l1":
            Loss_intensity = F.l1_loss(fused_image, image_fused)
        else:
            Loss_intensity = F.mse_loss(fused_image, image_fused)

        return Loss_intensity


class L_Intensity_Consist(nn.Module):
    def __init__(self):
        super(L_Intensity_Consist, self).__init__()

    def forward(self, image_visible, image_infrared, image_fused, ir_compose, consist_mode="l1"):
        if consist_mode == "l2":
            Loss_intensity = (F.mse_loss(image_visible, image_fused) + ir_compose * F.mse_loss(image_infrared, image_fused))/2
        else:
            Loss_intensity = (F.l1_loss(image_visible, image_fused) + ir_compose * F.l1_loss(image_infrared, image_fused))/2
        return Loss_intensity


class GradientMaxLoss(nn.Module):
    def __init__(self):
        super(GradientMaxLoss, self).__init__()
        self.sobel_x = nn.Parameter(torch.FloatTensor([[-1, 0, 1],
                                                       [-2, 0, 2],
                                                       [-1, 0, 1]]).view(1, 1, 3, 3), requires_grad=False)
        self.sobel_y = nn.Parameter(torch.FloatTensor([[-1, -2, -1],
                                                       [0, 0, 0],
                                                       [1, 2, 1]]).view(1, 1, 3, 3), requires_grad=False)
        self.padding = (1, 1, 1, 1)

    def forward(self, image_A, image_B, image_fuse, regular):
        gradient_A_x, gradient_A_y = self.gradient(image_A)
        gradient_B_x, gradient_B_y = self.gradient(image_B)
        # 计算融合图像的梯度
        gradient_fuse_x, gradient_fuse_y = self.gradient(image_fuse)
        # 计算梯度幅值最大值一致性损失
        if regular == True:
            loss = 5 * (torch.abs(gradient_A_x - gradient_B_x) * F.l1_loss(gradient_fuse_x, torch.max(gradient_A_x, gradient_B_x)) + torch.abs(gradient_A_y - gradient_B_y) * F.l1_loss(gradient_fuse_y, torch.max(gradient_A_y, gradient_B_y))).mean()
        else:
            loss = F.l1_loss(gradient_fuse_x, torch.max(gradient_A_x, gradient_B_x)) + F.l1_loss(gradient_fuse_y, torch.max(gradient_A_y, gradient_B_y))
        return loss

    def gradient(self, image):
        image = F.pad(image, self.padding, mode='replicate')
        gradient_x = F.conv2d(image, self.sobel_x, padding=0)
        gradient_y = F.conv2d(image, self.sobel_y, padding=0)
        return torch.abs(gradient_x), torch.abs(gradient_y)


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel=1):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def ssim(img1, img2, window_size=24, window=None, size_average=True, val_range=None):
    # Value range can be different from 255. Other common ranges are 1 (sigmoid) and 2 (tanh).
    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1

        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0
        L = max_val - min_val
    else:
        L = val_range

    padd = 0
    (_, channel, height, width) = img1.size()
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel).to(img1.device)

    mu1 = F.conv2d(img1, window, padding=padd, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2

    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2

    v1 = 2.0 * sigma12 + C2
    v2 = sigma1_sq + sigma2_sq + C2
    cs = torch.mean(v1 / v2)  # contrast sensitivity

    ssim_map = ((2 * mu1_mu2 + C1) * v1) / ((mu1_sq + mu2_sq + C1) * v2)

    if size_average:
        ret = ssim_map.mean()
    else:
        ret = ssim_map.mean(1).mean(1).mean(1)

    return 1 - ret


class L_SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True, val_range=None):
        super(L_SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.val_range = val_range

        # Assume 1 channel for SSIM
        self.channel = 1
        self.window = create_window(window_size)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
        (_, channel_2, _, _) = img2.size()

        if channel != channel_2 and channel == 1:
            img1 = torch.concat([img1, img1, img1], dim=1)
            channel = 3

        if channel == self.channel and self.window.dtype == img1.dtype:
            window = self.window
        else:
            window = create_window(self.window_size, channel).to(img1.device).type(img1.dtype)
            self.window = window
            self.channel = channel

        return ssim(img1, img2, window=window, window_size=self.window_size, size_average=self.size_average)
