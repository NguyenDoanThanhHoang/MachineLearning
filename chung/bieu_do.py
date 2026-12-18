"""Vẽ biểu đồ sai số cho từng mô hình (<tên>/log/bieu_do.png) và tấm ảnh so sánh (results/anh_so_sanh.png):  python run.py bang-diem"""
import os, sys, csv
import numpy as np, cv2
sys.stdout.reconfigure(encoding='utf-8')
from common import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

so = lambda x, n=4: f'{x:.{n}f}'.replace('.', ',')


def ve(L, ten, ra):
    x = np.arange(1, len(L) + 1); f, a = plt.subplots(figsize=(8.4, 3.8), dpi=130)
    a.plot(x, L, color='#257de0', lw=2, solid_capstyle='round'); a.plot(x[-1], L[-1], 'o', ms=8, color='#257de0', mec='white', mew=2, clip_on=False)
    a.annotate(so(L[-1]), (x[-1], L[-1]), xytext=(0, 12), textcoords='offset points', ha='right', color='#222', fontsize=11, fontweight='bold')
    a.set_title(f'Sai số huấn luyện của {ten} qua {len(L)} vòng', loc='left', fontsize=13, fontweight='bold', color='#222', pad=12); a.set_xlabel('Vòng', color='#555'); a.set_ylabel('Sai số', color='#555')
    a.set_xlim(1, max(2, len(L))); a.grid(axis='y', color='#eceff2', lw=1); a.set_axisbelow(True); a.tick_params(colors='#555', length=0)
    for k in ('top', 'right', 'left'): a.spines[k].set_visible(False)
    a.yaxis.set_major_formatter(lambda v, _: f'{v:g}'.replace('.', ',')); a.spines['bottom'].set_color('#c9cfd6'); f.tight_layout(); f.savefig(ra); plt.close(f)


def anh_so_sanh():
    """Một tấm ảnh gồm mọi cách làm đã có ảnh mẫu, qua 4 mức nhiễu."""
    from PIL import Image, ImageDraw, ImageFont
    B = RESULTS; N, R = '00882N.png', (slice(150, 390), slice(60, 380))
    ms = [m for m in ['SIBA', 'RPFNet'] + HAI_BUOC + ['Deno-IF', 'DSPFusion'] if os.path.exists(os.path.join(B, m, 'mau', f'nhieu50_{N}'))]
    if not ms or not os.path.isdir(NOISY): return print('(chưa có bộ ảnh nên giữ nguyên anh_so_sanh.png cũ)')
    font = next((ImageFont.truetype(p, 22) for p in ('C:/Windows/Fonts/calibrib.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf') if os.path.exists(p)), None) or ImageFont.load_default()
    cot = ['Ảnh thường', 'Ảnh nhiệt'] + [{'loc-roi-SIBA': 'Lọc nhiễu trước, rồi SIBA'}.get(m, m) for m in ms]; W, H, L, T = 320, 240, 130, 38
    tam = Image.new('RGB', (L + len(cot) * (W + 6), T + 4 * (H + 6)), 'white'); d = ImageDraw.Draw(tam)
    for j, c in enumerate(cot): d.text((L + j * (W + 6) + 4, 8), c, 'black', font)
    for i, (s, t) in enumerate(zip(SETS, ('Ảnh sạch', 'Nhiễu nhẹ', 'Nhiễu vừa', 'Nhiễu nặng'))):
        d.text((6, T + i * (H + 6) + H // 2 - 12), t, 'black', font)
        for j, a in enumerate([read_test_vi(s, N), cv2.cvtColor(read_ir('test', N), cv2.COLOR_GRAY2RGB)] + [cv2.cvtColor(cv2.imread(os.path.join(B, m, 'mau', f'{s}_{N}')), cv2.COLOR_BGR2RGB) for m in ms]):
            tam.paste(Image.fromarray(a[R]), (L + j * (W + 6), T + i * (H + 6)))
    tam.save(os.path.join(B, 'anh_so_sanh.png')); print('-> results/anh_so_sanh.png')


if __name__ == '__main__':
    for m in MODELS:
        for phan in ('', 'giai-doan-1', 'giai-doan-2'):
            d = os.path.join(ROOT, m, 'log', phan); p = os.path.join(d, 'nhat_ky.csv')
            if not os.path.exists(p): continue
            with open(p) as f: L = np.array([float(r['loss']) for r in csv.DictReader(f)])
            ve(L, m + (', giai đoạn ' + phan[-1] if phan else ''), os.path.join(d, 'bieu_do.png')); print('->', os.path.relpath(os.path.join(d, 'bieu_do.png'), ROOT).replace(os.sep, '/'))
    anh_so_sanh()
