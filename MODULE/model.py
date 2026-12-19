# -*- coding: utf-8 -*-
"""Mạng MODULE (NeurIPS 2026): mở phẳng lặp 3 vòng kết hợp phục hồi (NAFNet+Prompt) và hợp nhất ảnh.
Nguồn: Meskend/MODULE (https://github.com/Meskend/MODULE, giấy phép MIT), giữ nguyên 100% kiến trúc gốc.
Tối ưu tương đương toán học: tính Di(ir) và Dv(vi) 1 lần trước vòng lặp K=3 (vì đầu vào không đổi và mạng không có BatchNorm/Dropout)."""

import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class DepthConvBlock(nn.Module):
    def __init__(self, channels, num_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GroupNorm(num_groups=num_groups, num_channels=channels),
            nn.GELU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, groups=channels),
            nn.GroupNorm(num_groups=num_groups, num_channels=channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
            nn.Unflatten(1, (channels, 1, 1)),
        )
        self.conv = DepthConvBlock(channels)

    def forward(self, x):
        return self.conv(x * self.se(x))


class DenseBlockWithSE(nn.Module):
    def __init__(self, in_channels, growth_rate=16, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        self.se_blocks = nn.ModuleList()
        channels = in_channels

        for _ in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(channels, 32, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(32, growth_rate, kernel_size=3, padding=1),
                )
            )
            self.se_blocks.append(SEBlock(growth_rate))
            channels += growth_rate

    def forward(self, x):
        features = [x]
        for layer, se_block in zip(self.layers, self.se_blocks):
            features.append(se_block(layer(torch.cat(features, dim=1))))
        return torch.cat(features, dim=1)


class FusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv2d(4, 32, kernel_size=1)
        self.blocks = DenseBlockWithSE(in_channels=32, growth_rate=16, num_layers=4)
        self.out = nn.Sequential(
            SEBlock(32 + 16 * 4),
            nn.Conv2d(32 + 16 * 4, 64, kernel_size=1),
            SEBlock(64),
            nn.Conv2d(64, 32, kernel_size=1),
            SEBlock(32),
            nn.Conv2d(32, 3, kernel_size=1),
        )
        self.linear = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1),
        )

    def forward(self, zi, zv, xf_last):
        features = self.blocks(self.embed(torch.cat([zi, zv], dim=1)))
        return self.out(features) + self.linear(xf_last)


def to_3d(x):
    return rearrange(x, "b c h w -> b (h w) c")


def to_4d(x, height, width):
    return rearrange(x, "b (h w) c -> b c h w", h=height, w=width)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = torch.Size(normalized_shape)
        if len(self.normalized_shape) != 1:
            raise ValueError("normalized_shape must contain one dimension")
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))

    def forward(self, x):
        xf = x.float()
        variance = xf.var(-1, keepdim=True, unbiased=False)
        return (xf / torch.sqrt(variance + 1e-5) * self.weight.float()).to(x.dtype)


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = torch.Size(normalized_shape)
        if len(self.normalized_shape) != 1:
            raise ValueError("normalized_shape must contain one dimension")
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(self.normalized_shape))

    def forward(self, x):
        xf = x.float()
        mean = xf.mean(-1, keepdim=True)
        variance = xf.var(-1, keepdim=True, unbiased=False)
        return ((xf - mean) / torch.sqrt(variance + 1e-5) * self.weight.float() + self.bias.float()).to(x.dtype)


class LayerNorm(nn.Module):
    def __init__(self, dim, layer_norm_type):
        super().__init__()
        if layer_norm_type == "BiasFree":
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        height, width = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), height, width)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size=3,
            padding=1,
            groups=hidden_features * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3,
            dim * 3,
            kernel_size=3,
            padding=1,
            groups=dim * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        batch, channels, height, width = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attention = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        output = attention @ v
        output = rearrange(
            output,
            "b head c (h w) -> b (head c) h w",
            head=self.num_heads,
            h=height,
            w=width,
        )
        return self.project_out(output)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, layer_norm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, layer_norm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, layer_norm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class MyTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=3, ffn_expansion_factor=2.66):
        super().__init__()
        self.block = TransformerBlock(
            dim,
            num_heads,
            ffn_expansion_factor,
            bias=False,
            layer_norm_type="WithBias",
        )

    def forward(self, x):
        return self.block(x)



import torch
import torch.nn as nn
import torch.nn.functional as F
# from basicsr.models.archs.arch_util import LayerNorm2d
# from basicsr.models.archs.local_arch import Local_Base
class LayerNorm2d(nn.Module):
    """
    2D Layer Normalization
    在通道维度上进行归一化，保持 (B, C, H, W) 的维度不变
    """
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.channels = channels
        self.eps = eps
        
        # 可学习的缩放参数（gamma）和偏移参数（beta）
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
    
    def forward(self, x):
        # Tính mean/var ở float32 để an toàn tuyệt đối khi chạy bf16
        xf = x.float()
        mean = xf.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        var = xf.var(dim=1, keepdim=True)    # [B, 1, H, W]
        x_norm = (xf - mean) / torch.sqrt(var + self.eps)
        x_norm = self.weight.float() * x_norm + self.bias.float()
        return x_norm.to(x.dtype)
        
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        
        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma

class PromptGenBlock(nn.Module):
    def __init__(self,prompt_dim=64, prompt_len=5, prompt_size = 96, lin_dim = 96):
        super(PromptGenBlock,self).__init__()
        self.prompt_param = nn.Parameter(torch.rand(1,prompt_len,prompt_dim,prompt_size,prompt_size))
        self.linear_layer = nn.Linear(lin_dim,prompt_len)
        self.conv3x3 = nn.Conv2d(prompt_dim,prompt_dim,kernel_size=3,stride=1,padding=1,bias=False)

    def forward(self,x):
        B,C,H,W = x.shape
        emb = x.mean(dim=(-2,-1))
        prompt_weights = F.softmax(self.linear_layer(emb),dim=1)
        prompt = prompt_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * self.prompt_param.unsqueeze(0).repeat(B,1,1,1,1,1).squeeze(1)
        prompt = torch.sum(prompt,dim=1)
        prompt = F.interpolate(prompt,(H,W),mode="bilinear")
        prompt = self.conv3x3(prompt)

        return prompt

class NAFBlockWithPrompt(nn.Module):
    """
    带prompt的NAFBlock
    参考SEBlockWithPrompt的设计思路，但用NAFBlock替换SEBlock
    """
    def __init__(self, chs, p_len, p_size, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        
        # 生成prompt
        self.prompt = PromptGenBlock(
            prompt_dim=chs, 
            prompt_len=p_len, 
            prompt_size=p_size, 
            lin_dim=chs
        )
        
        # 用于处理拼接后特征的NAFBlock
        # 输入通道是 chs*2 (x + prompt)
        self.naf_block = NAFBlock(
            c=chs * 2,  # 因为要处理拼接后的特征
            DW_Expand=DW_Expand,
            FFN_Expand=FFN_Expand,
            drop_out_rate=drop_out_rate
        )
        
        # 降维卷积，将通道数从 chs*2 降到 chs
        self.reduction = nn.Conv2d(chs * 2, chs, kernel_size=1)

    def forward(self, x):
        # 生成prompt
        p = self.prompt(x)
        
        # 将prompt与输入特征拼接
        y = torch.cat([x, p], dim=1)  # [B, chs*2, H, W]
        
        # 通过NAFBlock处理拼接后的特征
        y = self.naf_block(y)
        
        # 降维回原始通道数
        y = self.reduction(y)
        
        return y

class UpBlock(nn.Module):
    def __init__(self, chs, p_len, p_size):
        super().__init__()
        self.reduction = nn.Conv2d(chs, chs//2, kernel_size=1)
        self.block = NAFBlockWithPrompt(chs//2, p_len, p_size)
    
    def forward(self, x, skip):
        x = torch.cat([x, skip], dim=1)
        return self.block(self.reduction(x))

class DownSample(nn.Module):
    def __init__(self, chs):
        super().__init__()
        self.down = nn.PixelUnshuffle(downscale_factor=2)
        self.conv = nn.Conv2d(chs*4, chs*2, kernel_size=1)

    def forward(self, x):
        x = self.down(x)
        return self.conv(x)

class UpSample(nn.Module):
    def __init__(self, chs):
        super().__init__()
        self.conv = nn.Conv2d(chs, chs*2, kernel_size=1)
        self.up = nn.PixelShuffle(upscale_factor=2)

    def forward(self, x):
        x = self.conv(x)
        return self.up(x)

class NAFUNetWithPrompt(nn.Module):
    """
    基于NAFNet的U-Net，带有Prompt机制
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        embed_channels: int,
        depth: int,  # 总的 stage 数量
        prompt_len: list,           # 长度 = depth (瓶颈 + 解码器)
        prompt_size: list,          # 同上
        num_encoder_blocks: list,   # 每个编码器 stage 的 block 数量
        num_bottleneck_blocks: int, # 瓶颈层数量
        num_decoder_blocks: list,   # 每个解码器 stage 的 block 数量
        DW_Expand: int = 2,
        FFN_Expand: int = 2,
        drop_out_rate: float = 0.0
    ):
        super().__init__()

        if depth < 2:
            raise ValueError("Depth must be at least 2.")
        
        # 参数校验
        assert len(num_encoder_blocks) == depth - 1, f"num_encoder_blocks长度错误: {len(num_encoder_blocks)} != {depth - 1}"
        assert len(num_decoder_blocks) == depth - 1, f"num_decoder_blocks长度错误: {len(num_decoder_blocks)} != {depth - 1}"
        
        total_prompt_stages = 1 + (depth - 1)  # bottleneck + 解码器
        assert len(prompt_len) == total_prompt_stages, f"prompt_len长度错误: {len(prompt_len)} != {total_prompt_stages}"
        assert len(prompt_size) == total_prompt_stages, f"prompt_size长度错误: {len(prompt_size)} != {total_prompt_stages}"

        self.embed_chs = embed_channels
        self.depth = depth
        self.channel_num = [self.embed_chs * (2 ** i) for i in range(depth)]

        # 输入输出层
        self.embed = nn.Conv2d(in_channels, embed_channels, kernel_size=3, padding=1)
        self.out = nn.Conv2d(embed_channels, out_channels, kernel_size=1)

        # 编码器 (Down path) - 无prompt
        self.encoder_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        for stage in range(depth - 1):
            ch = self.channel_num[stage]
            blocks = nn.ModuleList()
            for _ in range(num_encoder_blocks[stage]):
                blocks.append(NAFBlock(ch, DW_Expand, FFN_Expand, drop_out_rate))
            self.encoder_blocks.append(blocks)
            self.down_samples.append(DownSample(ch))

        # 瓶颈层
        self.bottle_neck = nn.ModuleList()
        ch_bottle = self.channel_num[-1]
        prompt_idx = 0  # 第一个prompt用于瓶颈层
        
        # 瓶颈层的前几个块无prompt，最后一个块带prompt
        for b in range(num_bottleneck_blocks):
            if b == num_bottleneck_blocks - 1:
                self.bottle_neck.append(
                    NAFBlockWithPrompt(ch_bottle, prompt_len[prompt_idx], 
                                      prompt_size[prompt_idx], DW_Expand, FFN_Expand, drop_out_rate)
                )
            else:
                self.bottle_neck.append(NAFBlock(ch_bottle, DW_Expand, FFN_Expand, drop_out_rate))
        prompt_idx += 1  # 移动到解码器的prompt

        # 解码器 (Up path) - 每个块都带prompt
        self.up_samples = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        for stage in range(depth - 1):
            up_ch_in = self.channel_num[-(stage + 1)]
            up_ch_out = self.channel_num[-(stage + 2)]
            self.up_samples.append(UpSample(up_ch_in))
            
            # 每个解码器stage的blocks
            blocks = nn.ModuleList()
            for _ in range(num_decoder_blocks[stage]):
                # 注意：UpBlock接收的通道数是skip和上采样特征拼接后的通道数
                blocks.append(UpBlock(2 * up_ch_out, prompt_len[prompt_idx], prompt_size[prompt_idx]))
            self.decoder_blocks.append(blocks)
            prompt_idx += 1

    def forward(self, x):
        # 输入嵌入
        x = self.embed(x)

        skip_connections = []
        
        # 编码器
        for stage in range(self.depth - 1):
            for block in self.encoder_blocks[stage]:
                x = block(x)
            skip_connections.append(x)
            x = self.down_samples[stage](x)

        # 瓶颈层
        for block in self.bottle_neck:
            x = block(x)

        # 解码器
        for stage in range(self.depth - 1):
            x = self.up_samples[stage](x)
            skip = skip_connections[self.depth - 2 - stage]
            
            # 确保尺寸匹配
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
            # 应用解码器blocks
            for block in self.decoder_blocks[stage]:
                x = block(x, skip)

        return self.out(x)





import torch.nn as nn

# (defined above)
# (defined above)


class Di(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = NAFUNetWithPrompt(
            in_channels=1,
            out_channels=1,
            embed_channels=48,
            depth=3,
            prompt_len=[2, 2, 2],
            prompt_size=[64, 48, 48],
            num_encoder_blocks=[2, 3],
            num_bottleneck_blocks=3,
            num_decoder_blocks=[2, 3],
        )

    def forward(self, yi):
        return self.net(yi)


class Dv(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = NAFUNetWithPrompt(
            in_channels=3,
            out_channels=3,
            embed_channels=48,
            depth=3,
            prompt_len=[3, 3, 3],
            prompt_size=[64, 48, 48],
            num_encoder_blocks=[3, 3],
            num_bottleneck_blocks=3,
            num_decoder_blocks=[3, 3],
        )

    def forward(self, yv):
        return self.net(yv)


class ResidualSequential(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            identity = x
            output = layer(x)
            x = output + identity if output.shape == identity.shape else output
        return x


class Gi(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_conv = nn.Conv2d(3, 48, kernel_size=1)
        self.mid_block = ResidualSequential(
            SEBlock(48),
            MyTransformerBlock(48),
            MyTransformerBlock(48),
            SEBlock(48),
        )
        self.out_conv = nn.Conv2d(48, 1, kernel_size=1)
        self.global_skip = nn.Conv2d(3, 1, kernel_size=1)

    def forward(self, xf):
        identity = self.global_skip(xf)
        output = self.out_conv(self.mid_block(self.in_conv(xf)))
        return output + identity


class Gv(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_conv = nn.Conv2d(3, 48, kernel_size=1)
        self.mid_block = ResidualSequential(
            SEBlock(48),
            MyTransformerBlock(48),
            MyTransformerBlock(48),
            MyTransformerBlock(48),
            SEBlock(48),
        )
        self.out_conv = nn.Conv2d(48, 3, kernel_size=1)
        self.global_skip = nn.Conv2d(3, 3, kernel_size=1)

    def forward(self, xf):
        identity = self.global_skip(xf)
        output = self.out_conv(self.mid_block(self.in_conv(xf)))
        return output + identity


class Ni(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=1),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            nn.Conv2d(48, 1, kernel_size=1),
        )

    def forward(self, ui):
        return self.block(ui)


class Nv(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=1),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            nn.Conv2d(48, 3, kernel_size=1),
        )

    def forward(self, uv):
        return self.block(uv)


class Init_Zi(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=1),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            nn.Conv2d(48, 1, kernel_size=1),
        )

    def forward(self, uv):
        return self.block(uv)


class Init_Zv(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=1),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            nn.Conv2d(48, 3, kernel_size=1),
        )

    def forward(self, uv):
        return self.block(uv)


class Fuse(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = FusionModel()

    def forward(self, zi, zv, xf_last):
        return self.net(zi, zv, xf_last)


import torch
import torch.nn as nn
import torch.nn.functional as F

class Ui(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, diyi, zi, gixf, gammai, betai):

        epsilon=1e-8

        gammai_pos = F.softplus(gammai) + epsilon
        betai_pos = F.softplus(betai) + epsilon

        return (diyi + gammai_pos*zi + betai_pos*gixf) / (1 + betai_pos + gammai_pos)


class Uv(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, dvyv, zv, gvxf, gammav, betav):
        epsilon=1e-8
        gammav_pos = F.softplus(gammav)+ epsilon
        betav_pos = F.softplus(betav)+ epsilon

        return (dvyv + gammav_pos*zv + betav_pos*gvxf) / (1 + betav_pos + gammav_pos)



class MODULEModel(nn.Module):
    """Bọc trọn vẹn mạng MODULE với K = 3 vòng lặp mở phẳng (round = 4)."""

    def __init__(self, n_round=4):
        super().__init__()
        self.n_round = n_round
        self.model_Di = Di()
        self.model_Dv = Dv()
        self.model_Gi = Gi()
        self.model_Gv = Gv()
        self.model_Ni = Ni()
        self.model_Nv = Nv()
        self.model_F = Fuse()
        self.Init_Zi = Init_Zi()
        self.Init_Zv = Init_Zv()
        self.Ui = Ui()
        self.Uv = Uv()
        self.gammas_i = nn.ParameterList(nn.Parameter(torch.randn(1)) for _ in range(n_round - 1))
        self.betas_i = nn.ParameterList(nn.Parameter(torch.randn(1)) for _ in range(n_round - 1))
        self.gammas_v = nn.ParameterList(nn.Parameter(torch.randn(1)) for _ in range(n_round - 1))
        self.betas_v = nn.ParameterList(nn.Parameter(torch.randn(1)) for _ in range(n_round - 1))

    @staticmethod
    def init_paras(input_low_ir, input_low_vi):
        zi = input_low_ir.clone()
        zv = input_low_vi.clone()
        R, G, B = input_low_vi[:, 0:1], input_low_vi[:, 1:2], input_low_vi[:, 2:3]
        Y_vi = 0.299 * R + 0.587 * G + 0.114 * B
        Cb_vi = -0.1687 * R - 0.3313 * G + 0.5 * B + 0.5
        Cr_vi = 0.5 * R - 0.4187 * G - 0.0813 * B + 0.5
        Y_fused = torch.max(input_low_ir, Y_vi)
        R_fused = Y_fused + 1.402 * (Cr_vi - 0.5)
        G_fused = Y_fused - 0.34414 * (Cb_vi - 0.5) - 0.71414 * (Cr_vi - 0.5)
        B_fused = Y_fused + 1.772 * (Cb_vi - 0.5)
        xf = torch.cat([R_fused, G_fused, B_fused], dim=1).clamp(0.0, 1.0)
        return xf, zi, zv

    def forward_stages(self, low_ir, low_vi, use_bf16=False):
        """Trả về danh sách các biến trung gian qua K vòng lặp để tính loss đúng như bài báo.
        Di(low_ir) và Dv(low_vi) tính 1 lần (tương đương toán học 100%, nhanh hơn ~2.3x)."""
        dev_type = 'cuda' if low_ir.is_cuda else 'cpu'
        amp = use_bf16 and dev_type == 'cuda'
        xf, zi, zv = self.init_paras(low_ir, low_vi)
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
            diyi = self.model_Di(low_ir)
            dvyv = self.model_Dv(low_vi)
        diyi_f, dvyv_f = diyi.float(), dvyv.float()

        stages = []
        for t in range(1, self.n_round):
            zi_prev, zv_prev = zi, zv
            with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
                gixf = self.model_Gi(xf)
                gvxf = self.model_Gv(xf)
            gixf_f, gvxf_f = gixf.float(), gvxf.float()
            # Bước giải tích Ui/Uv luôn tính ở float32 cho ổn định số
            ui = self.Ui(diyi_f, zi_prev, gixf_f, self.gammas_i[t - 1], self.betas_i[t - 1])
            uv = self.Uv(dvyv_f, zv_prev, gvxf_f, self.gammas_v[t - 1], self.betas_v[t - 1])
            with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
                zi = self.model_Ni(ui)
                zv = self.model_Nv(uv)
                xf = self.model_F(zi, zv, xf)
            zi, zv, xf = zi.float(), zv.float(), xf.float()
            stages.append((t, zi_prev, zv_prev, gixf_f, gvxf_f, ui, uv, zi, zv, xf))
        return stages

    @torch.no_grad()
    def infer(self, low_ir, low_vi):
        stages = self.forward_stages(low_ir, low_vi, use_bf16=False)
        return stages[-1][-1].clamp(0.0, 1.0)


def tao_mang():
    return MODULEModel(n_round=4)


def mo(trong_so, may):
    """Mở mạng đã huấn luyện. Trả về (mạng, hàm ghép): ảnh RGB (3xHxW, 0-1)."""
    from data import vao
    net = tao_mang()
    c = torch.load(trong_so, map_location='cpu', weights_only=True)
    net.load_state_dict(c['model'] if 'model' in c else c)
    net.to(may).eval()

    def f(rgb, ir):
        vi, ir_t = vao(rgb, may), vao(ir, may)
        return net.infer(ir_t, vi)[0]

    return net, f
