"""Bộ ảnh MSRS: đường dẫn, đọc ảnh, tạo nhiễu.   Chạy một lần để tải ảnh:  python data.py
1. Tải MSRS (khoảng 0,7 GB), thứ duy nhất không có sẵn trong thư mục này. Đã có thì chép vào data/MSRS/ (trong đó có train/ và test/) để khỏi tải.
2. Rắc nhiễu lên 182 ảnh đêm của phần thi, ba mức 15, 25, 50. Máy nào làm cũng ra giống hệt nhau.
3. Xem máy có đủ thư viện và GPU không."""
import os, sys, json, random, hashlib, shutil, stat, subprocess, importlib.util
import numpy as np, cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = next((d for d in (os.path.join(ROOT, 'data'), os.path.join(ROOT, '..', 'data')) if os.path.isdir(os.path.join(d, 'MSRS'))), os.path.join(ROOT, 'data'))      # có sẵn ở thư mục cha thì dùng luôn, khỏi tải lại
MSRS, NOISY = os.path.join(DATA, 'MSRS'), os.path.join(DATA, 'MSRS_nhieu')       # ảnh gốc; ảnh đêm đã rắc nhiễu
SIGMAS = [15, 25, 50]
SETS = ['sach'] + [f'nhieu{s}' for s in SIGMAS]         # 4 phần thi: ảnh sạch và 3 mức nhiễu
NGUON, PHIEN_BAN = 'https://github.com/Linfeng-Tang/MSRS.git', '5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5'
MA = {      # số ảnh và mã kiểm tra, để chắc chắn mọi máy dùng đúng một bộ ảnh
    'MSRS': {
        'train/ir': (1083, '1e9b11d21c5dbf22b75dedf5c606f6d47be5e7906ef21e1f3d9da1ed1618c6a2'),
        'train/vi': (1083, 'afd2e2cde84fef226c04458edf11b162c51e502d46da6e572717f654b48ce22e'),
        'test/ir': (361, '8c447e0d9105469cc0769ac63b1674e1e1497a45e98ce28d2cd9b5b791fbb8cd'),
        'test/vi': (361, '722f9b715054e0eb2dc13367421d7c977cecbb2bddb6033a583eecf48b8875f1'),
        'test/Segmentation_labels': (361, 'f6b87f8b182f9786aef5f352bd92043ebd64640c01d149690ebfc9af907fd53e'),
    },
    'MSRS_nhieu': {
        'nhieu15': (182, '79311a31074c8ecc3546dda8fe21e3d8468256b3e3e1ce262851c21240216548'),
        'nhieu25': (182, '9ca66adee12d4c3c889a8869ce51e2afb3187c4d2a0300d0e42c895386868cd8'),
        'nhieu50': (182, 'a73c38edb3d6308945e0f69e7f3f8d477b6be5ec538290e5059f02938a72cc32'),
    }}


def names(split, night_only=False):
    out = sorted(f for f in os.listdir(os.path.join(MSRS, split, 'vi')) if f.endswith('.png'))
    return [f for f in out if f[5] == 'N'] if night_only else out           # tên ảnh: chữ cuối D là ngày, N là đêm


def set_names(s):
    return names('test') if s == 'sach' else names('test', night_only=True)


def read_vi(split, n):           # ảnh thường, RGB uint8
    return cv2.cvtColor(cv2.imread(os.path.join(MSRS, split, 'vi', n)), cv2.COLOR_BGR2RGB)


def read_ir(split, n):           # ảnh nhiệt, xám uint8
    return cv2.imread(os.path.join(MSRS, split, 'ir', n), cv2.IMREAD_GRAYSCALE)


def read_test_vi(s, n):          # ảnh thường của một phần thi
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


def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def save_json(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8', newline='\n') as f: json.dump(o, f, ensure_ascii=False, indent=1)


def load_json(p):
    with open(p, encoding='utf-8') as f: return json.load(f)


# ------------------------------------------------------------------ python data.py
def xoa(d):
    def go(f, p, _): os.chmod(p, stat.S_IWRITE); f(p)
    shutil.rmtree(d, onerror=go)


def tai():
    print('Tải bộ ảnh MSRS (khoảng 0,7 GB)...', flush=True)
    g = os.path.join(DATA, '_tai_msrs'); git = lambda *x: subprocess.run(['git', *x], check=True)
    if os.path.isdir(g): xoa(g)
    git('clone', '--filter=blob:none', '--no-checkout', NGUON, g); git('-C', g, 'sparse-checkout', 'set', *MA['MSRS']); git('-C', g, 'checkout', '--quiet', PHIEN_BAN)
    os.makedirs(MSRS, exist_ok=True)
    for x in ('train', 'test'): shutil.move(os.path.join(g, x), os.path.join(MSRS, x))
    xoa(g)


def kiem_anh():
    ok = True
    for d, (so, ma) in MA['MSRS'].items():
        p = os.path.join(MSRS, *d.split('/')); fs = sorted(f for f in os.listdir(p) if f.endswith('.png')) if os.path.isdir(p) else []; h = hashlib.sha256()
        for f in fs:
            h.update(f.encode())
            with open(os.path.join(p, f), 'rb') as g: h.update(g.read())
        dung = (len(fs), h.hexdigest()) == (so, ma); ok &= dung; print(('  đúng  ' if dung else '  SAI   ') + f'MSRS/{d}: {len(fs)}/{so} ảnh')
    return ok


def tao_nhieu():
    ok = True
    for s in SIGMAS:
        d = os.path.join(NOISY, f'nhieu{s}'); os.makedirs(d, exist_ok=True); h, ds = hashlib.sha256(), names('test', night_only=True)
        for n in ds:
            x = add_noise(read_vi('test', n), s, int(n[:5])); h.update(x.tobytes()); p = os.path.join(d, n)
            if not os.path.exists(p): cv2.imwrite(p, cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
        dung = [len(ds), h.hexdigest()] == list(MA['MSRS_nhieu'][f'nhieu{s}']); ok &= dung; print(('  đúng  ' if dung else '  SAI   ') + f'ảnh nhiễu mức {s}: {len(ds)} ảnh')
    return ok


def kiem_may():
    """Chỉ in ra để biết, không chặn."""
    thieu = [x for x in ('torch', 'scipy', 'einops', 'kornia', 'matplotlib') if importlib.util.find_spec(x) is None]
    print('  thư viện: ' + ('đủ' if not thieu else f'THIẾU {", ".join(thieu)}. Gõ: pip install -r requirements.txt'))
    if 'torch' not in thieu:
        import torch
        print('  GPU: ' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHÔNG THẤY. Huấn luyện thì cần GPU NVIDIA, hoặc thuê máy bằng modal_app.py'))
    if not ROOT.isascii(): print(f'  đường dẫn có dấu tiếng Việt: {ROOT}. Đổi tên thư mục, nếu không máy sẽ không đọc được ảnh')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if not os.path.isdir(os.path.join(MSRS, 'train', 'vi')): tai()
    print('Bộ ảnh')
    if not kiem_anh(): sys.exit(f'Bộ ảnh không khớp bản gốc. Xoá thư mục {MSRS} rồi chạy lại.')
    if not tao_nhieu(): sys.exit(f'Ảnh nhiễu không khớp bản gốc. Cài đúng numpy==2.3.4, xoá {NOISY} rồi chạy lại.')
    print('Máy'); kiem_may()
