"""Tự kiểm tra bộ chấm điểm. Chạy:  python chung/kiem_tra/kiem_tra.py
  1. So với bộ công cụ MATLAB gốc: 8 thước đo, 6 mẫu ảnh, số gốc đã chạy sẵn và lưu ở thư mục mau/ bên cạnh
  2. Thử các tình huống biết trước đáp án (chép y nguyên thì phải điểm tối đa, thêm nhiễu thì điểm phải tụt...)
"""
import os, sys
import numpy as np, cv2
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
import metrics as M
from common import load_json, add_noise, read_ir, read_vi, gray
loi = []


def thu(ten, dung, them=''):
    print(('  ĐẠT   ' if dung else '  HỎNG  ') + ten + (f'  ({them})' if them else ''))
    if not dung: loi.append(ten)


D = os.path.join(HERE, 'mau'); doc = lambda k, x: cv2.imread(os.path.join(D, f'{k}_{x}.png'), cv2.IMREAD_GRAYSCALE)
print('1) So với bộ công cụ gốc')
goc, lech = load_json(os.path.join(D, 'gia_tri_goc.json'))['gia_tri'], {}
for k, g in goc.items():
    m = M.all_metrics(doc(k, 'hopnhat'), doc(k, 'nhiet'), doc(k, 'thuong'))
    for t in g:
        if g[t] is not None: lech[t] = max(lech.get(t, 0), abs(m[t] - g[t]))      # None: bản gốc chia cho 0 (mẫu 6 chép y nguyên ảnh nhiệt)
for t, x in lech.items(): thu(f'{t} khớp bản gốc', x < 1e-6, f'lệch lớn nhất {x:.1e}')

print('2) Tình huống biết trước đáp án')
A, B = doc('1', 'nhiet'), doc('1', 'thuong')
m = M.all_metrics(A, A, A)
thu('ba ảnh giống hệt nhau: SSIM = 1, VIF = 2, Nabf = 0', abs(m['SSIM'] - 1) < 1e-9 and abs(m['VIF'] - 2) < 1e-6 and m['Nabf'] < 1e-9)
A, B = read_ir('test', '00758N.png'), gray(read_vi('test', '00758N.png'))      # ảnh đủ cỡ: thước đo MI cần nhiều điểm ảnh mới đáng tin
F = np.maximum(A, B); truoc = M.all_metrics(F, A, B)
tot = [M.all_metrics(np.maximum(A, gray(add_noise(read_vi('test', '00758N.png'), s, 758))), A, B) for s in (15, 25, 50)]
for t, cao in M.HIGHER_IS_BETTER.items():
    day = [truoc[t]] + [x[t] for x in tot]
    thu(f'{t}: nhiễu càng nặng điểm càng tệ', all((a > b) if cao else (a < b) for a, b in zip(day, day[1:])), ' -> '.join(f'{x:.3f}' for x in day))
L = np.zeros((120, 160), np.uint8); L[40:80, 60:90] = 2; T, R = M.vung_nguoi(L)
x = np.full((120, 160), 50, np.uint8); thu('người cùng màu với nền: "người nổi bật" = 50%', abs(M.nguoi_noi_bat(x, T, R) - .5) < 1e-9)
x[40:80, 60:90] = 200; thu('người sáng hơn hẳn nền: "người nổi bật" = 100%', abs(M.nguoi_noi_bat(x, T, R) - 1) < 1e-9)
print('\nKẾT QUẢ: ' + ('bộ chấm điểm ĐÚNG.' if not loi else f'{len(loi)} chỗ HỎNG: {loi}'))
sys.exit(1 if loi else 0)
