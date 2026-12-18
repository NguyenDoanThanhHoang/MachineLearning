"""Dùng chung cho mọi file: đường dẫn, tên mô hình, đọc ảnh, cách tạo nhiễu."""
import os, json, random
import numpy as np, cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MSRS = os.path.join(ROOT, 'data', 'MSRS')               # bộ ảnh gốc
NOISY = os.path.join(ROOT, 'data', 'MSRS_nhieu')        # ảnh đêm đã rắc nhiễu
RESULTS = os.path.join(ROOT, 'results')                 # ảnh ghép và bảng điểm
MODELS = [m for m in ('SIBA', 'RPFNet', 'Deno-IF', 'DSPFusion') if os.path.isdir(os.path.join(ROOT, m))]     # mỗi mô hình một thư mục cùng tên
HAI_BUOC = ['loc-roi-SIBA']                             # lọc nhiễu kiểu cũ trước, rồi đưa vào SIBA
MOC = ['moc-loc-roi-max', 'moc-lay-max', 'moc-chep-thuong', 'moc-chep-nhiet']       # các mốc không dùng AI
TRONG_SO = {m: os.path.join(ROOT, m, 'log', 'final.pth') for m in MODELS}
SIGMAS = [15, 25, 50]
SETS = ['sach'] + [f'nhieu{s}' for s in SIGMAS]         # 1 kịch bản sạch + 3 mức nhiễu


def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def names(split, night_only=False):
    out = sorted(f for f in os.listdir(os.path.join(MSRS, split, 'vi')) if f.endswith('.png'))
    return [f for f in out if f[5] == 'N'] if night_only else out           # tên ảnh: chữ cuối D là ngày, N là đêm


def set_names(s):
    return names('test') if s == 'sach' else names('test', night_only=True)


def read_vi(split, n):           # ảnh thường, RGB uint8
    return cv2.cvtColor(cv2.imread(os.path.join(MSRS, split, 'vi', n)), cv2.COLOR_BGR2RGB)


def read_ir(split, n):           # ảnh nhiệt, xám uint8
    return cv2.imread(os.path.join(MSRS, split, 'ir', n), cv2.IMREAD_GRAYSCALE)


def read_test_vi(s, n):          # ảnh thường của một kịch bản thi
    return read_vi('test', n) if s == 'sach' else cv2.cvtColor(cv2.imread(os.path.join(NOISY, s, n)), cv2.COLOR_BGR2RGB)


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def add_noise(rgb, sigma, key):
    """Nhiễu Gauss. Cùng (sigma, key) thì luôn ra đúng một kiểu nhiễu, trên mọi máy."""
    n = np.random.default_rng([int(sigma), int(key)]).normal(0.0, sigma, rgb.shape)
    return np.clip(np.round(rgb.astype(np.float64) + n), 0, 255).astype(np.uint8)


def vao(x, may='cuda'):
    """Ảnh uint8 -> tensor 1 x kênh x cao x rộng, giá trị 0-1."""
    import torch
    x = x.astype(np.float32) / 255.0
    return torch.from_numpy((x[None] if x.ndim == 2 else x.transpose(2, 0, 1)).copy())[None].to(may)


def save_json(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8', newline='\n') as f: json.dump(o, f, ensure_ascii=False, indent=1)


def load_json(p):
    with open(p, encoding='utf-8') as f: return json.load(f)


def so_tien_trinh():
    """Chấm điểm bằng mấy tiến trình cùng lúc? Mỗi tiến trình cần khoảng 0,8 GB RAM, nên máy ít RAM thì chạy ít đi."""
    try:
        if os.name == 'nt':
            import ctypes
            class M(ctypes.Structure): _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ('tp', 'ap', 'tpf', 'apf', 'tv', 'av', 'ex')]
            m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); ram = m.ap / 2 ** 30
        else:
            with open('/proc/meminfo') as f: ram = int(next(x for x in f if x.startswith('MemAvailable')).split()[1]) / 2 ** 20
    except Exception: ram = 4.0
    return max(1, min(16, (os.cpu_count() or 2) - 2, int(ram / 0.8)))
