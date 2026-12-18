"""Chuẩn bị:  python run.py chuan-bi
1. Tải bộ ảnh MSRS (khoảng 0,7 GB), thứ duy nhất không có sẵn trong repo. Đã có thì chép vào data/MSRS/ để khỏi tải.
2. Rắc nhiễu lên 182 ảnh đêm của phần thi, ba mức 15, 25, 50. Máy nào làm cũng ra giống hệt nhau.
3. Xem máy có đủ điều kiện huấn luyện không."""
import os, sys, hashlib, shutil, stat, subprocess, importlib.util
sys.stdout.reconfigure(encoding='utf-8')
from common import *

NGUON, PHIEN_BAN = 'https://github.com/Linfeng-Tang/MSRS.git', '5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5'


def xoa(d):
    def go(f, p, _): os.chmod(p, stat.S_IWRITE); f(p)
    shutil.rmtree(d, onerror=go)


def tai(can):
    print('Tải bộ ảnh MSRS (khoảng 0,7 GB)...', flush=True)
    g = os.path.join(ROOT, 'data', '_tai_msrs'); git = lambda *x: subprocess.run(['git', *x], check=True)
    if os.path.isdir(g): xoa(g)
    git('clone', '--filter=blob:none', '--no-checkout', NGUON, g); git('-C', g, 'sparse-checkout', 'set', *can); git('-C', g, 'checkout', '--quiet', PHIEN_BAN)
    os.makedirs(MSRS, exist_ok=True)
    for x in ('train', 'test'): shutil.move(os.path.join(g, x), os.path.join(MSRS, x))
    xoa(g)


def kiem_msrs(chuan):
    ok = True
    for d, c in chuan.items():
        p = os.path.join(MSRS, *d.split('/')); fs = sorted(f for f in os.listdir(p) if f.endswith('.png')) if os.path.isdir(p) else []; h = hashlib.sha256()
        for f in fs:
            h.update(f.encode())
            with open(os.path.join(p, f), 'rb') as g: h.update(g.read())
        dung = {'so_anh': len(fs), 'sha256': h.hexdigest()} == c; ok &= dung
        print(('  đúng  ' if dung else '  SAI   ') + f'MSRS/{d}: {len(fs)}/{c["so_anh"]} ảnh')
    return ok


def tao_nhieu(chuan):
    ok = True
    for s in SIGMAS:
        d = os.path.join(NOISY, f'nhieu{s}'); os.makedirs(d, exist_ok=True); h, ds = hashlib.sha256(), names('test', night_only=True)
        for n in ds:
            x = add_noise(read_vi('test', n), s, int(n[:5])); h.update(x.tobytes()); p = os.path.join(d, n)
            if not os.path.exists(p): cv2.imwrite(p, cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
        dung = {'so_anh': len(ds), 'sha256_pixel': h.hexdigest()} == chuan[f'nhieu{s}']; ok &= dung
        print(('  đúng  ' if dung else '  SAI   ') + f'MSRS_nhieu/nhieu{s}: {len(ds)} ảnh')
    return ok


def kiem_may():
    """Chỉ in ra để biết, không chặn."""
    thieu = [x for x in ('torch', 'scipy', 'einops', 'kornia', 'info_nce', 'PIL', 'matplotlib') if importlib.util.find_spec(x) is None]
    print('  thư viện: ' + ('đủ' if not thieu else f'THIẾU {", ".join(thieu)}. Gõ: pip install -r requirements.txt'))
    if 'torch' not in thieu:
        import torch
        g = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None; v = g.total_memory / 2 ** 30 if g else 0
        print('  GPU: ' + (f'{g.name}, {v:.0f} GB' + ('' if v >= 7.5 else '. Đủ cho SIBA, RPFNet, Deno-IF; riêng DSPFusion cần từ 8 GB') if g else 'KHÔNG THẤY. Huấn luyện thì cần GPU NVIDIA, hoặc thuê máy bằng modal_app.py'))
    if not ROOT.isascii(): print(f'  đường dẫn có dấu tiếng Việt: {ROOT}. Đổi tên thư mục, nếu không máy sẽ không đọc được ảnh')


def main():
    chuan = load_json(os.path.join(ROOT, 'chung', 'ma_kiem_tra.json'))
    if not os.path.isdir(os.path.join(MSRS, 'train', 'vi')): tai(list(chuan['MSRS']))
    print('Bộ ảnh')
    if not kiem_msrs(chuan['MSRS']): sys.exit('Bộ ảnh không khớp bản gốc. Xoá thư mục data/MSRS rồi chạy lại.')
    if not tao_nhieu(chuan['MSRS_nhieu']): sys.exit('Ảnh nhiễu không khớp bản gốc. Cài đúng numpy==2.3.4, xoá data/MSRS_nhieu rồi chạy lại.')
    print('Máy'); kiem_may()


if __name__ == '__main__':
    main()
