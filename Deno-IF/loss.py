"""Hai phần: (1) tự đoán ảnh sạch từ chính ảnh nhiễu để làm đích học, (2) tính sai số so với đích đó.

Khác code đi kèm bài báo hai chỗ:
- Bước đoán ảnh sạch viết lại bằng phép nhân ma trận cho nhanh. Cùng công thức, kết quả lệch nhiều nhất 0,03 trên thang 255.
- Sai số tính trên ảnh CHƯA cắt về 0-1. Làm như bản gốc thì điểm nào rơi xuống dưới 0 sẽ đen vĩnh viễn: thử trên MSRS 3 lần đều chết 97-100% điểm ảnh.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import rgb2ycbcr


# ------------------------------------------------------------------ 1. tự đoán ảnh sạch
def gradient_la(x):
    sobel = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    grad = F.conv2d(x, sobel, padding=1)
    return grad


def get_gaussian_kernel(kernel_size=5, sigma=1, channels=3, device=0):
    x_coord = torch.arange(kernel_size)
    x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
    y_grid = x_grid.t()
    xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()

    mean = (kernel_size - 1) / 2.
    variance = sigma ** 2.
    gaussian_kernel = (1. / (2. * math.pi * variance)) * torch.exp(-torch.sum((xy_grid - mean) ** 2., dim=-1) / (2 * variance))
    gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
    gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
    gaussian_kernel = gaussian_kernel.repeat(channels, 1, 1, 1)
    gaussian_filter = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=kernel_size, groups=channels,
                                bias=False, padding=kernel_size // 2)
    gaussian_filter.weight.data = gaussian_kernel
    gaussian_filter.weight.requires_grad = False
    return gaussian_filter.to(device)


def gaussian_blur(x):
    blur_layer = get_gaussian_kernel(channels=x.shape[1], device=x.device)
    for k in range(2):
        x = blur_layer(x)
    return x


def compute_alpha(x):
    """Ảnh này nhiễu cỡ nào? Đo bằng cách làm mờ rồi xem đường nét đổi bao nhiêu."""
    B,C,H,W = x.shape
    if C==1:
        grad_x = gradient_la(x)
    else:
        x_ycbcr = rgb2ycbcr(x)
        grad_x = gradient_la(x_ycbcr[:,0:1,:,:])
    if C==1:
        grad_blur_x = gradient_la(gaussian_blur(x))
    else:
        blur_ycbcr = rgb2ycbcr(gaussian_blur(x))
        grad_blur_x = gradient_la(blur_ycbcr[:,0:1,:,:])
    grad_change = torch.mean(torch.abs(grad_x-grad_blur_x), dim=[1, 2, 3])
    return grad_change


def _pinv(C):
    """Nghịch đảo của C = alpha*I + (ma trận đối xứng không âm). Phân tích Cholesky 64 bit: nhanh hơn pinv nhiều lần, kết quả như nhau.
    Khi alpha = 0 thì C có thể suy biến, lúc đó dùng lại đúng pinv của bản gốc."""
    L, hong = torch.linalg.cholesky_ex(C.double())
    d = torch.diagonal(L, dim1=-2, dim2=-1)
    if bool(hong.any()) or bool((d.amin(-1) < 1e-4 * d.amax(-1)).any()):
        return torch.linalg.pinv(C, hermitian=True)
    return torch.cholesky_inverse(L).to(C.dtype)


_bang = {}


def _bang_dich(C, H, W, k3, k1, k2, dev):
    """Bảng tra: sau khi dịch ảnh thì điểm p lấy từ đâu (xuoi), và điểm p chạy tới đâu (nguoc). Tính một lần rồi dùng mãi."""
    key = (C, H, W, k3, k1, k2, str(dev))
    if key not in _bang:
        c, h, w = (t.flatten()[:, None] for t in torch.meshgrid(*(torch.arange(n, device=dev) for n in (C, H, W)), indexing='ij'))
        k, j, i = (t.flatten()[None] for t in torch.meshgrid(*(torch.arange(n, device=dev) for n in (k3, k2, k1)), indexing='ij'))
        nap = lambda d: ((c + d * k) % C * H + (h + d * i) % H) * W + (w + d * j) % W
        _bang[key] = (nap(-1), nap(1))
    return _bang[key]


def _chuyen_vi_nhan(M, A, khoi=1024):
    """M^T @ A với ma trận rất cao (49.152 hàng): cắt thành từng khối 1.024 hàng rồi cộng lại. Cùng phép tính, GPU chạy nhanh hơn."""
    B, P, m = M.shape; k = P // khoi
    return (M.reshape(B * k, khoi, m).transpose(1, 2) @ A.reshape(B * k, khoi, A.shape[2])).reshape(B, k, m, A.shape[2]).sum(1)


def low_rank(X, w_alpha, w_beta, w_gamma, iters=30, k1=12, k2=12, S0=None):
    """X: (B,C,H,W) trong [0,1]. Trả về ảnh đã bớt nhiễu. Công thức (6)-(9) của bài báo, tính bằng nhân ma trận."""
    B, C, H, W = X.shape; k3 = 2 if C > 1 else 1; P, Q, mk = C * H * W, k1 * k2 * k3, (H * W) // 64
    xuoi, nguoc = _bang_dich(C, H, W, k3, k1, k2, X.device); nguoc = nguoc[None].expand(B, P, Q)
    a, g, g2 = w_alpha.view(B, 1, 1), w_gamma.view(B, 1, 1), w_gamma.view(B, 1)
    I = torch.eye(mk, device=X.device, dtype=X.dtype); x = X.reshape(B, P)
    S = (torch.clamp(torch.randn_like(X), 0, 1) if S0 is None else S0).reshape(B, P)
    M = torch.eye(P, mk, device=X.device, dtype=X.dtype).expand(B, P, mk); N = torch.eye(mk, Q, device=X.device, dtype=X.dtype).expand(B, mk, Q)
    L = x
    for _ in range(1, iters):
        adj = (M @ N).gather(1, nguoc).sum(2) / Q
        L = torch.clamp((x - S + g2 * adj) / (g2 + 1), 0, 1)
        S = (x - L) / (w_beta + 1)
        A = L[:, xuoi]
        M = 2 * g * ((A @ N.transpose(1, 2)) @ _pinv(a * I + 2 * g * (N @ N.transpose(1, 2))))
        N = 2 * g * (_pinv(a * I + 2 * g * _chuyen_vi_nhan(M, M)) @ _chuyen_vi_nhan(M, A))
    return L.reshape(B, C, H, W)


# ------------------------------------------------------------------ 2. sai số
def gradient(x):
    sobel = torch.tensor([[0, -1, 0], [-1, 2, 0], [0, 0, 0]], device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    grad = F.conv2d(x, sobel, padding=1)
    return grad


def anh_chua_cat(net):
    """Gắn một "tai nghe" vào lớp cuối để lấy ảnh trước khi bị cắt về 0-1."""
    giu = {}
    net.output.register_forward_hook(lambda m, i, o: giu.__setitem__('x', o))
    return lambda: giu['x']


def ycbcr(x):
    """Giống rgb2ycbcr nhưng không cắt về 0-1."""
    R, G, B = x[:, 0] * 255, x[:, 1] * 255, x[:, 2] * 255
    return torch.stack((0.257 * R + 0.504 * G + 0.098 * B + 16.0, -0.148 * R - 0.291 * G + 0.439 * B + 128.0, 0.439 * R - 0.368 * G - 0.071 * B + 128.0), 1) / 255


def nuclear(X, k1, k2, k3):
    """Nuclear norm của ma trận ghép từ mọi phiên bản dịch chuyển của ảnh (cỡ 49.152 x 288).
    Tổng giá trị kỳ dị của A = tổng căn bậc hai trị riêng của A^T A, mà A^T A chính là bảng tự tương quan của ảnh, tính bằng FFT được ngay."""
    X = X.double(); B, C, H, W = X.shape
    R = torch.fft.irfftn(torch.fft.rfftn(X, dim=(1, 2, 3)).abs() ** 2, s=(C, H, W), dim=(1, 2, 3))
    k, i, j = (t.flatten() for t in torch.meshgrid(*(torch.arange(n, device=X.device) for n in (k3, k1, k2)), indexing='ij'))
    G = R[:, (k[:, None] - k) % C, (i[:, None] - i) % H, (j[:, None] - j) % W]
    return torch.linalg.eigvalsh(G).clamp_min(1e-8).sqrt().sum(-1).mean()
