"""Công thức các thước đo, viết bằng Python, không cần MATLAB. Mọi ảnh là ảnh xám uint8.
    F = ảnh ghép,  A = ảnh nhiệt,  B = ảnh thường (khi thi có nhiễu: LUÔN dùng ảnh thường SẠCH).

Viết theo bộ công cụ MATLAB "Evaluation-for-Image-Fusion" mà nhiều bài báo dùng, đã đối chiếu lệch không quá 0,000000005 (chung/kiem_tra/kiem_tra.py).
Cố ý sửa hai lỗi của bộ gốc:
  Nabf : bộ gốc đưa nhầm thứ tự ba bức ảnh. Ở đây đưa đúng.
  SSIM : bộ gốc đưa ảnh thang 0-255 nhưng hàm lại hiểu là thang 0-1. Ở đây dùng đúng thang 255.
Vì vậy SSIM và Nabf không so trực tiếp được với số in trong các bài báo khác.
"""
import numpy as np
from scipy.ndimage import correlate1d

_EPS = 1e-12


# ------------------------------------------------------------------ nhóm "chỉ nhìn ảnh hợp nhất"
def entropy(img):
    h = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def sd(F):
    return float(F.astype(np.float64).std())


def sf(F):
    F = F.astype(np.float64)
    return float(np.sqrt(np.mean(np.diff(F, axis=0) ** 2) + np.mean(np.diff(F, axis=1) ** 2)))


def ag(F):
    gy, gx = np.gradient(F.astype(np.float64))
    r, c = F.shape
    return float(np.sqrt((gx ** 2 + gy ** 2) / 2).sum() / ((r - 1) * (c - 1)))


# ------------------------------------------------------------------ nhóm "so với hai ảnh nguồn"
def _joint_entropy(X, Y):
    # bản MATLAB cộng 1 vào ảnh uint8 (bão hoà ở 255) nên hai mức 254 và 255 bị gộp; giữ nguyên để số khớp nhau
    x, y = np.minimum(X.astype(np.int64), 254), np.minimum(Y.astype(np.int64), 254)
    h = np.bincount((x * 256 + y).ravel(), minlength=65536).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def mi(F, A, B):
    hf = entropy(F)
    return (entropy(A) + hf - _joint_entropy(F, A)) + (entropy(B) + hf - _joint_entropy(F, B))


def _corr2(x, y):
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > _EPS else 0.0


def scd(F, A, B):
    F, A, B = (t.astype(np.float64) for t in (F, A, B))
    return _corr2(F - B, A) + _corr2(F - A, B)


def _gauss1d(n, sigma):
    x = np.arange(n) - (n - 1) / 2
    k = np.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def _filt_valid(X, k):
    r = len(k) // 2
    Y = correlate1d(correlate1d(X, k, axis=0, mode='constant'), k, axis=1, mode='constant')
    return Y[r:-r, r:-r]


def _vifp(ref, dist):
    ref, dist = ref.astype(np.float64), dist.astype(np.float64)
    sn, num, den = 2.0, 0.0, 0.0
    for scale in range(1, 5):
        n = 2 ** (4 - scale + 1) + 1
        k = _gauss1d(n, n / 5.0)
        if scale > 1:
            ref, dist = _filt_valid(ref, k)[::2, ::2], _filt_valid(dist, k)[::2, ::2]
        m1, m2 = _filt_valid(ref, k), _filt_valid(dist, k)
        s1 = np.maximum(_filt_valid(ref * ref, k) - m1 * m1, 0)
        s2 = np.maximum(_filt_valid(dist * dist, k) - m2 * m2, 0)
        s12 = _filt_valid(ref * dist, k) - m1 * m2
        g = s12 / (s1 + 1e-10)
        sv = s2 - g * s12
        lo1 = s1 < 1e-10
        g[lo1] = 0; sv[lo1] = s2[lo1]; s1 = np.where(lo1, 0, s1)
        lo2 = s2 < 1e-10
        g[lo2] = 0; sv[lo2] = 0
        neg = g < 0
        sv[neg] = s2[neg]; g[neg] = 0
        sv = np.where(sv <= 1e-10, 1e-10, sv)
        num += np.log10(1 + g * g * s1 / (sv + sn)).sum()
        den += np.log10(1 + s1 / sn).sum()
    return float(num / den) if den > 0 else 0.0


def vif(F, A, B):
    return _vifp(A, F) + _vifp(B, F)


def _sobel_q(X):
    # conv2(...,'same') với nhân [-1 0 1;-2 0 2;-1 0 1] và [1 2 1;0 0 0;-1 -2 -1]; biên đệm 0
    X = X.astype(np.float64)
    s, d = np.array([1., 2., 1.]), np.array([-1., 0., 1.])
    gx = -correlate1d(correlate1d(X, d, axis=1, mode='constant'), s, axis=0, mode='constant')
    gy = correlate1d(correlate1d(X, d, axis=0, mode='constant'), s, axis=1, mode='constant')
    return gx, gy


def qabf(F, A, B):
    Tg, kg, Dg, Ta, ka, Da = 0.9994, -15, 0.5, 0.9879, -22, 0.8

    def edge(X):
        gx, gy = _sobel_q(X)
        g = np.sqrt(gx * gx + gy * gy)
        with np.errstate(divide='ignore', invalid='ignore'):
            a = np.where(gx == 0, np.pi / 2, np.arctan(gy / np.where(gx == 0, 1, gx)))
        return g, a

    gA, aA = edge(A); gB, aB = edge(B); gF, aF = edge(F)

    def q(gS, aS):
        with np.errstate(divide='ignore', invalid='ignore'):
            G = np.where(gS > gF, gF / np.where(gS == 0, 1, gS), np.where(gS == gF, gF, gS / np.where(gF == 0, 1, gF)))
        Al = 1 - np.abs(aS - aF) / (np.pi / 2)
        return (Tg / (1 + np.exp(kg * (np.clip(G, None, 40) - Dg)))) * (Ta / (1 + np.exp(ka * (Al - Da))))

    QA, QB = q(gA, aA), q(gB, aB)
    d = (gA + gB).sum()
    return float((QA * gA + QB * gB).sum() / d) if d > 0 else 0.0


def nabf(F, A, B):
    """Nabf (Petrovic, bản sửa của Shreyamsha Kumar). Thấp = tốt. Thứ tự ảnh ĐÚNG: (hợp nhất, nhiệt, thường)."""
    Td, wmin, Lg, Nrg, kg, sg, Nra, ka, sa = 2, 0.001, 1.5, 0.9999, 19, 0.5, 0.9995, 22, 0.5

    def edge(X):
        X = np.pad(X.astype(np.float64), 1, mode='reflect')
        s, d = np.array([1., 2., 1.]) / 8, np.array([-1., 0., 1.])
        gv = correlate1d(correlate1d(X, d, axis=1, mode='constant'), s, axis=0, mode='constant')[1:-1, 1:-1]
        gh = correlate1d(correlate1d(X, d, axis=0, mode='constant'), s, axis=1, mode='constant')[1:-1, 1:-1]
        g = np.sqrt(gv * gv + gh * gh)
        with np.errstate(divide='ignore', invalid='ignore'):
            a = np.where((gv == 0) & (gh == 0), 0, np.arctan(gv / gh))
        return g, np.nan_to_num(a)

    gA, aA = edge(A); gB, aB = edge(B); gF, aF = edge(F)

    def q(gS, aS):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.where((gS == 0) | (gF == 0), 0, np.minimum(gS, gF) / np.where(np.maximum(gS, gF) == 0, 1, np.maximum(gS, gF)))
        ang = np.abs(np.abs(aS - aF) - np.pi / 2) * 2 / np.pi
        return np.sqrt(Nrg / (1 + np.exp(-kg * (r - sg))) * Nra / (1 + np.exp(-ka * (ang - sa))))

    QA, QB = q(gA, aA), q(gB, aB)
    wA = np.where(gA >= Td, gA ** Lg, wmin); wB = np.where(gB >= Td, gB ** Lg, wmin)
    na = (gF > gA) & (gF > gB)
    return float((na * ((1 - QA) * wA + (1 - QB) * wB)).sum() / (wA + wB).sum())


def _ssim(x, y, L=255.0):
    x, y = x.astype(np.float64), y.astype(np.float64)
    k = _gauss1d(11, 1.5)
    f = lambda t: correlate1d(correlate1d(t, k, axis=0, mode='nearest'), k, axis=1, mode='nearest')
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mx, my = f(x), f(y)
    sx, sy, sxy = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
    return float((((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sx + sy + C2))).mean())


def ssim(F, A, B):
    return 0.5 * _ssim(F, A) + 0.5 * _ssim(F, B)


# ------------------------------------------------------------------ người có nổi bật trên nền không
def vung_nguoi(L):
    """L: nhãn có sẵn của MSRS (2 = người). Trả về (vùng người, vành nền cách người 5-20 điểm ảnh), hoặc None nếu người quá nhỏ."""
    import cv2
    T = (L == 2).astype(np.uint8)
    if T.sum() < 150:
        return None
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    R = (cv2.dilate(T, k(20)) > 0) & (cv2.dilate(T, k(4)) == 0) & (L == 0)
    return (T > 0, R) if R.sum() >= 300 else None


def nguoi_noi_bat(F, T, R):
    """Bốc một điểm trên người và một điểm ở nền sát bên: xác suất điểm trên người SÁNG HƠN. 0.5 = chìm vào nền, 1 = nổi hẳn."""
    ht, hr = np.bincount(F[T], minlength=256) / T.sum(), np.bincount(F[R], minlength=256) / R.sum()
    return float((ht * (np.cumsum(hr) - 0.5 * hr)).sum())


# ------------------------------------------------------------------ gọi một lần cho mỗi ảnh
HIGHER_IS_BETTER = {'VIF': True, 'Qabf': True, 'SCD': True, 'MI': True, 'SSIM': True, 'Nabf': False}


def all_metrics(F, A, B):
    assert F.dtype == A.dtype == B.dtype == np.uint8 and F.shape == A.shape == B.shape and F.ndim == 2, \
        f'cần 3 ảnh xám uint8 cùng cỡ, nhận {F.dtype}{F.shape} {A.dtype}{A.shape} {B.dtype}{B.shape}'
    va, vb = _vifp(A, F), _vifp(B, F)
    return {'VIF': va + vb, 'VIF_nhiet': va, 'VIF_thuong': vb, 'Qabf': qabf(F, A, B), 'SCD': scd(F, A, B), 'MI': mi(F, A, B),
            'SSIM': ssim(F, A, B), 'Nabf': nabf(F, A, B), 'EN': entropy(F), 'SD': sd(F), 'SF': sf(F)}
