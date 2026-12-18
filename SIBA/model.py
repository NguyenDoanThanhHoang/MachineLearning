"""Mạng SIBA: lấy chính ảnh nhiệt và ảnh thường làm bản đồ chú ý cho nhau.
Theo bài báo "The Source Image is the Best Attention for Infrared and Visible Image Fusion", ICCV 2025, dựa trên code đi kèm bài báo."""
import numbers
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from einops import rearrange


class se_module(nn.Module):
    def __init__(self, channel, reduction=16):
        super(se_module, self).__init__()
        assert channel >= reduction
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, int(channel // reduction), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(int(channel // reduction), channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = y.view(b, c)
        y = self.fc(y)
        y = y.view(b, c, 1, 1)
        return x * y


class CBSM(nn.Module):
    def __init__(self, boosting_channel, reduction=16):
        super(CBSM, self).__init__()
        self.conv1 = nn.Conv2d(1, boosting_channel, 3, 1, 1)
        self.conv2 = nn.Conv2d(boosting_channel, boosting_channel, 3, 1, 1)
        self.act = nn.PReLU()
        self.se = se_module(boosting_channel, reduction)

    def forward(self, source_image):
        tmp = self.conv2(self.act(self.conv1(source_image)))
        return self.act(self.se(tmp))


class Res_SE(nn.Module):
    def __init__(self, in_channel, out_channel, kernel=3, stride=1, padding=1, reduction=16, use_res=True, use_se=True):
        super(Res_SE, self).__init__()
        self.use_res = use_res
        if in_channel != out_channel:
            self.res_conv = nn.Conv2d(in_channel, out_channel, 1, 1, 0)
        else:
            self.res_conv = nn.Identity()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel, stride, padding)
        self.conv2 = nn.Conv2d(out_channel, out_channel, kernel, stride, padding)
        self.act = nn.PReLU()
        if use_se:
            self.se = se_module(out_channel,reduction)
        else:
            self.se = nn.Identity()

    def forward(self, input):
        res = self.res_conv(input)

        out = self.act(self.conv1(input))
        out = self.conv2(out)
        out = self.se(out)

        if self.use_res:
            out = self.act(out+res)
        else:
            out = self.act(out)
        return out


class TransformerBlock_SA(nn.Module):
    def __init__(self,
                 in_channel,
                 out_channel,
                 num_heads=8,
                 ffn_expansion_factor=1.,
                 qkv_bias=False,):
        super(TransformerBlock_SA, self).__init__()

        if out_channel != in_channel:
            self.conv = nn.Conv2d(in_channel, out_channel, 1, 1, 0)
        else:
            self.conv = nn.Identity()

        self.norm1 = LayerNorm(out_channel, 'WithBias')
        self.attn = Self_Attention(out_channel, num_heads=num_heads, qkv_bias=qkv_bias,)

        self.norm2 = LayerNorm(out_channel, 'WithBias')
        self.mlp = Mlp(in_features=out_channel,ffn_expansion_factor=ffn_expansion_factor,)

    def forward(self, x):
        x = self.conv(x)
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlock_CA(nn.Module):
    def __init__(self,
                 in_channel,
                 out_channel,
                 num_heads=8,
                 ffn_expansion_factor=1.,
                 qkv_bias=False):
        super(TransformerBlock_CA, self).__init__()

        if out_channel != in_channel:
            self.conv = nn.Conv2d(in_channel, out_channel, 1, 1, 0)
        else:
            self.conv = nn.Identity()

        self.norm1 = LayerNorm(out_channel, 'WithBias')
        self.attn = Cross_Attention(out_channel, num_heads=num_heads, qkv_bias=qkv_bias,)

        self.norm2 = LayerNorm(out_channel, 'WithBias')
        self.mlp = Mlp(in_features=out_channel,ffn_expansion_factor=ffn_expansion_factor,)

    def forward(self, x, weight):
        x = self.conv(x)
        x = x + self.attn(self.norm1(x), weight)
        x = x + self.mlp(self.norm2(x))
        return x


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class Self_Attention(nn.Module):
    def __init__(self,
                 dim,
                 num_heads=8,
                 qkv_bias=False,):
        super(Self_Attention, self).__init__()

        self.num_heads = num_heads
        self.scale = nn.Parameter(torch.ones(num_heads, 1, 1)) # torch.Size([8, 1, 1])
        self.qkv1 = nn.Conv2d(dim, dim*3, kernel_size=1, bias=qkv_bias)
        self.qkv2 = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=qkv_bias)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)

    def forward(self, x):

        b, c, h, w = x.shape

        qkv = self.qkv2(self.qkv1(x))

        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = self.proj(out)

        return out


class Cross_Attention(nn.Module):
    def __init__(self,
                 dim,
                 num_heads=8,
                 qkv_bias=False,):
        super(Cross_Attention, self).__init__()

        self.num_heads = num_heads
        self.scale = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv1 = nn.Conv2d(dim, dim*2, kernel_size=1, bias=qkv_bias)
        self.qkv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=qkv_bias)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)

    def forward(self, kv, q):

        b, c, h, w = kv.shape

        kv = self.qkv2(self.qkv1(kv))

        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = self.proj(out)

        return out


class Mlp(nn.Module):
    def __init__(self,
                 in_features,
                 ffn_expansion_factor = 2,
                 bias = False):
        super().__init__()

        hidden_features = int(in_features*ffn_expansion_factor)
        self.project_in = nn.Conv2d(in_features, hidden_features*2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features*2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, in_features, kernel_size=1, bias=bias)

    def forward(self, x):

        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)

        return x


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()

        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()

        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class SIBA(nn.Module):
    def __init__(self,in_cha=1,mid_cha=48,out_cha=1,SA_depths=1,CA_depths=1):

        super(SIBA, self).__init__()

        self.ir_conv = Res_SE(in_cha, mid_cha)
        self.vi_conv = Res_SE(in_cha, mid_cha)

        self.ir_sa = nn.ModuleList()
        self.vi_sa = nn.ModuleList()
        for i in range(SA_depths):
            self.ir_sa.append(TransformerBlock_SA(mid_cha,mid_cha))
            self.vi_sa.append(TransformerBlock_SA(mid_cha,mid_cha))

        self.weight_ir = CBSM(mid_cha)
        self.weight_irI = CBSM(mid_cha)
        self.weight_vi = CBSM(mid_cha)
        self.weight_viI = CBSM(mid_cha)

        self.ir2vi_ca = nn.ModuleList()
        self.irI2vi_ca = nn.ModuleList()
        self.vi2ir_ca = nn.ModuleList()
        self.viI2ir_ca = nn.ModuleList()
        for i in range(CA_depths):
            self.ir2vi_ca.append(TransformerBlock_CA(mid_cha,mid_cha))
            self.irI2vi_ca.append(TransformerBlock_CA(mid_cha,mid_cha))
            self.vi2ir_ca.append(TransformerBlock_CA(mid_cha,mid_cha))
            self.viI2ir_ca.append(TransformerBlock_CA(mid_cha,mid_cha))

        self.fuse_conv = nn.Sequential(Res_SE(mid_cha*4,mid_cha*2),
                                        Res_SE(mid_cha*2,mid_cha))

        self.out_conv = Res_SE(mid_cha,out_cha,use_se=False)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, ir, vi):
        ir_raw = ir
        ir_raw_invert = 1-ir
        vi_raw = vi
        vi_raw_invert = 1-vi

        ir = self.ir_conv(ir)
        vi = self.vi_conv(vi)

        # self attention
        ir_sa = ir
        vi_sa = vi
        for layer_ir, layer_vi in zip(self.ir_sa, self.vi_sa):
            ir_sa = layer_ir(ir_sa)
            vi_sa = layer_vi(vi_sa)

        w_ir = self.weight_ir(ir_raw)
        w_irI = self.weight_irI(ir_raw_invert)

        w_vi = self.weight_vi(vi_raw)
        w_viI = self.weight_viI(vi_raw_invert)

        # cross attention
        # w_ir, w_irI = q; vi_sa = k, v
        ir2vi_ca = vi_sa
        irI2vi_ca = vi_sa
        for layer_ir, layer_irI in zip(self.ir2vi_ca, self.irI2vi_ca):
            ir2vi_ca = layer_ir(ir2vi_ca, w_ir)
            irI2vi_ca = layer_irI(irI2vi_ca, w_irI)

        vi2ir_ca = ir_sa
        viI2ir_ca = ir_sa
        for layer_vi, layer_viI in zip(self.vi2ir_ca, self.viI2ir_ca):
            vi2ir_ca = layer_vi(vi2ir_ca, w_vi)
            viI2ir_ca = layer_viI(viI2ir_ca, w_viI)

        mixed = torch.cat([ir2vi_ca,vi2ir_ca,irI2vi_ca,viI2ir_ca],dim=1)
        mixed = self.fuse_conv(mixed)
        out = self.out_conv(mixed)

        return out


def mo(trong_so, may):
    """Mở mạng đã huấn luyện. Trả về (mạng, hàm ghép): ảnh thường RGB và ảnh nhiệt vào, độ sáng của ảnh ghép ra."""
    from common import vao, gray
    m = SIBA().to(may).eval(); m.load_state_dict(torch.load(trong_so, map_location=may, weights_only=True)['model'])
    return m, lambda rgb, ir: m(vao(ir, may), vao(gray(rgb), may)).clamp(0, 1)[0, 0]
