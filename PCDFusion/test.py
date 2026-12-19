"""Cho mô hình thi rồi chấm điểm:
    python test.py               Direct: đưa thẳng ảnh vào model             -> results/
    python test.py --denoise     Denoise-then-Fuse: lọc NLM rồi vào model    -> results_denoise/
    thêm --thu 5                 chỉ chạy thử 5 ảnh mỗi phần

Đề thi có 907 ảnh: 361 ảnh sạch, và 182 ảnh đêm ở ba mức nhiễu. Ảnh ghép LUÔN được so với ảnh gốc SẠCH: chép nhiễu sang là mất điểm.
Mỗi thư mục kết quả có:
    RESULTS.md                            bảng điểm để đọc
    diem_tung_anh.csv, phep_thu.csv    điểm của từng ảnh
    mau/                               vài ảnh màu để nhìn
    sach, nhieu15, nhieu25, nhieu50    toàn bộ ảnh ghép (không đưa lên GitHub vì nặng)
Chạy lại thì tự làm tiếp phần còn thiếu. Huấn luyện lại thì tự bỏ ảnh cũ. Muốn chấm lại không cần GPU: python test.py --chi-cham"""
import os, sys, csv, glob, time, hashlib, argparse
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    if '--chi-cham' in sys.argv or __name__ != '__main__': os.environ.setdefault(_k, '1')      # lúc chấm: mỗi tiến trình một luồng cho đỡ tốn RAM
import numpy as np, cv2
from data import *
import metrics
sys.stdout.reconfigure(encoding='utf-8')
LOC = '--denoise' in sys.argv
TRONG_SO, KQ = os.path.join(ROOT, 'log', 'final.pth'), os.path.join(ROOT, 'results_denoise' if LOC else 'results')
MAU = ['00758N.png', '01004N.png', '01250N.png', '00882N.png']
CHUAN = ['VIF', 'Qabf', 'SCD', 'MI', 'SSIM', 'Nabf']                        # 6 thước đo chuẩn trong ngành
BA = {'nhieu_lot_qua': 'Noise leakage ↓', 'chi_tiet_con_giu': 'Detail retention ↑', 'nguoi_noi_bat': 'Person saliency ↑'}       # 3 metric nhóm tự định nghĩa


# ------------------------------------------------------------------ 1. ghép ảnh
def loc_nhieu(x):
    """Bộ lọc nhiễu kiểu cũ Non-Local Means (2005), không phải AI, không học gì. Tự đoán mức nhiễu từ chính bức ảnh; ảnh sạch thì để nguyên."""
    s = float(np.median(np.abs(cv2.Laplacian(x.astype(np.float32), cv2.CV_32F))) / 0.6745 / np.sqrt(20))
    return cv2.fastNlMeansDenoising(x, None, h=0.9 * s, templateWindowSize=5, searchWindowSize=15) if s > 2 else x


def loc_mau(rgb):          # lọc riêng độ sáng và hai kênh màu
    return cv2.cvtColor(cv2.merge([loc_nhieu(c) for c in cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))]), cv2.COLOR_YCrCb2RGB)


def mo_mang():
    """-> hàm(ảnh thường, ảnh nhiệt) trả về (ảnh ghép xám để chấm, ảnh ghép màu để nhìn), đều uint8."""
    import torch, model
    mang, f = model.mo(TRONG_SO, 'cuda' if torch.cuda.is_available() else 'cpu')

    def run(rgb, ir):
        if LOC: rgb = loc_mau(rgb)
        with torch.no_grad(): x = f(rgb, ir).float().cpu().numpy() * 255
        hong = ~np.isfinite(x); run.co_loi = bool(hong.any()); x = np.clip(np.round(np.where(hong, 0, x)), 0, 255).astype(np.uint8)
        if x.ndim == 3: c = x.transpose(1, 2, 0); return gray(c), c             # mô hình ra thẳng ảnh màu
        yc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb); yc[..., 0] = x; return x, cv2.cvtColor(yc, cv2.COLOR_YCrCb2RGB)       # mô hình chỉ ghép độ sáng: mượn màu của ảnh thường
    run.so_tham_so = sum(p.numel() for p in mang.parameters()); run.co_loi = False
    return run


def ghep(thu=0):
    if not os.path.exists(TRONG_SO): sys.exit('Chưa có log/final.pth. Huấn luyện trước: python train.py')
    run, info_p, t0 = mo_mang(), os.path.join(KQ, 'thong_tin.json'), time.time(); os.makedirs(os.path.join(KQ, 'mau'), exist_ok=True)
    with open(TRONG_SO, 'rb') as g: ma = hashlib.sha256(g.read()).hexdigest()
    info = load_json(info_p) if os.path.exists(info_p) else {}
    if info and info.get('sha256') != ma:
        print('Trọng số đã đổi -> bỏ ảnh và điểm cũ, làm lại từ đầu.', flush=True); info = {}
        for p in [p for s in SETS + ['mau'] for p in glob.glob(os.path.join(KQ, s, '*.png'))] + [os.path.join(KQ, f) for f in ('phep_thu.csv', 'diem_tung_anh.csv')]:
            if os.path.exists(p): os.remove(p)
    info = {'trong_so': 'log/final.pth', 'sha256': ma, 'tham_so': run.so_tham_so, 'anh_loi_nan': info.get('anh_loi_nan', []), **{k: v for k, v in info.items() if k in ('ms_moi_anh', 'gpu')}}; save_json(info_p, info)

    def fuse(rgb, ir, ten):
        r = run(rgb, ir)
        if run.co_loi: print(f'CẢNH BÁO: {ten}: có điểm ảnh bị lỗi số, tạm tô đen', flush=True); info['anh_loi_nan'].append(ten); save_json(info_p, info)
        return r

    for s in SETS:
        os.makedirs(os.path.join(KQ, s), exist_ok=True)
        for n in set_names(s)[:thu or None]:
            p, pm = os.path.join(KQ, s, n), os.path.join(KQ, 'mau', f'{s}_{n}'); can_mau = n in MAU and not os.path.exists(pm)
            if os.path.exists(p) and not can_mau: continue
            y, c = fuse(read_test_vi(s, n), read_ir('test', n), f'{s}/{n}')
            if y.std() < 1: print('CẢNH BÁO: ảnh ra gần như một màu ->', s, n, flush=True)
            tmp = p[:-4] + '.tmp.png'; cv2.imwrite(tmp, y); os.replace(tmp, p)
            if can_mau: cv2.imwrite(pm, cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
        print(f'ghép xong phần {s}, {time.time() - t0:.0f}s', flush=True)

    # hai phép thử trên ảnh đêm
    p = os.path.join(KQ, 'phep_thu.csv'); co = {(r['anh'], int(r['sigma'])) for r in doc_csv(p)} if os.path.exists(p) else set()
    with open(p, 'a', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, ['anh', 'sigma', 'nhieu_lot_qua', 'chi_tiet_con_giu'])
        if not co: w.writeheader()
        for n in names('test', night_only=True)[:thu or None]:
            v, ir, key = read_vi('test', n), read_ir('test', n), int(n[:5])
            mo = cv2.GaussianBlur(v, (0, 0), 1.5); D = gray(v).astype(np.float64) - gray(mo)          # cùng cảnh nhưng bị xoá chi tiết nhỏ; D = chính phần bị xoá
            for sig in [0] + SIGMAS:
                if (n, sig) in co: continue
                s = f'nhieu{sig}' if sig else 'sach'; F1 = cv2.imread(os.path.join(KQ, s, n), cv2.IMREAD_GRAYSCALE).astype(np.float64); r = {'anh': n, 'sigma': sig, 'nhieu_lot_qua': ''}
                if sig:     # chụp "lần hai" cùng cảnh với hạt nhiễu khác: hai ảnh ra lệch nhau bao nhiêu thì nhiễu lọt qua bấy nhiêu
                    v1, v2 = add_noise(v, sig, key), add_noise(v, sig, key + 100000); F2 = fuse(v2, ir, f'{s}-lan2/{n}')[0].astype(np.float64)
                    r['nhieu_lot_qua'] = f'{(F1 - F2).std() / (gray(v1).astype(np.float64) - gray(v2)).std():.6f}'
                Fm = fuse(add_noise(mo, sig, key) if sig else mo, ir, f'{s}-mo/{n}')[0].astype(np.float64)
                r['chi_tiet_con_giu'] = f'{((F1 - Fm) * D).sum() / (D * D).sum():.6f}'; w.writerow(r); h.flush()

    if 'ms_moi_anh' not in info and not thu:        # tốc độ, ảnh 640 x 480
        import torch
        v, ir = read_vi('test', MAU[0]), read_ir('test', MAU[0])
        for _ in range(3): run(v, ir)
        t = time.time()
        for _ in range(20): run(v, ir)
        info['ms_moi_anh'], info['gpu'] = (time.time() - t) / 20 * 1000, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'; save_json(info_p, info)
    print(f'Ghép xong, {time.time() - t0:.0f}s. Ảnh lỗi: {len(info["anh_loi_nan"])}', flush=True)


# ------------------------------------------------------------------ 2. chấm điểm
def doc_csv(p):
    with open(p, encoding='utf-8') as f: return list(csv.DictReader(f))


def cham_mot(job):
    cv2.setNumThreads(1); s, n = job; F = cv2.imread(os.path.join(KQ, s, n), cv2.IMREAD_GRAYSCALE); v, ir = gray(read_vi('test', n)), read_ir('test', n)
    r = metrics.all_metrics(F, ir, v); vung = metrics.vung_nguoi(cv2.imread(os.path.join(MSRS, 'test', 'Segmentation_labels', n), cv2.IMREAD_UNCHANGED))
    r['nguoi_noi_bat'] = metrics.nguoi_noi_bat(F, *vung) if vung else ''
    r['den_kit'] = float(((F <= 1) & (np.maximum(ir, gray(read_test_vi(s, n))) > 30)).mean())       # điểm đáng ra phải sáng mà bị tô đen
    return {'bo': s, 'anh': n, **r}


def so_tien_trinh():
    """Mỗi tiến trình chấm cần khoảng 0,8 GB RAM, nên máy ít RAM thì chạy ít đi."""
    try:
        if os.name == 'nt':
            import ctypes
            class M(ctypes.Structure): _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ('tp', 'ap', 'tpf', 'apf', 'tv', 'av', 'ex')]
            m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); ram = m.ap / 2 ** 30
        else:
            with open('/proc/meminfo') as f: ram = int(next(x for x in f if x.startswith('MemAvailable')).split()[1]) / 2 ** 20
    except Exception: ram = 4.0
    return max(1, min(16, (os.cpu_count() or 2) - 2, int(ram / 0.8)))


def cham():
    from concurrent.futures import ProcessPoolExecutor
    ra, viec = os.path.join(KQ, 'diem_tung_anh.csv'), []
    if any(glob.glob(os.path.join(KQ, s, '*.png')) for s in SETS):          # không có ảnh ghép (vừa tải về) thì dùng điểm từng ảnh đã chấm sẵn
        viec = [(s, n) for s in SETS for n in set_names(s)]; thieu = [v for v in viec if not os.path.exists(os.path.join(KQ, *v))]
        if thieu: sys.exit(f'Thiếu {len(thieu)}/{len(viec)} ảnh ghép, chưa chấm được. Chạy: python test.py')
        if os.path.exists(ra) and os.path.getmtime(ra) > max(os.path.getmtime(os.path.join(KQ, *v)) for v in viec): viec = []
    if viec:
        with ProcessPoolExecutor(so_tien_trinh()) as ex: R = list(ex.map(cham_mot, viec, chunksize=8))
        with open(ra + '.tmp', 'w', newline='', encoding='utf-8') as f: w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows(R)
        os.replace(ra + '.tmp', ra)
    if not os.path.exists(ra): sys.exit('Chưa có ảnh ghép nào để chấm. Chạy: python test.py')

    T = {}          # (phần thi, thước đo) -> điểm từng ảnh
    for r in doc_csv(ra):
        for k, x in r.items():
            if k in ('bo', 'anh') or x == '': continue
            T.setdefault((r['bo'], k), []).append(float(x))
            if r['bo'] == 'sach' and r['anh'][5] == 'N': T.setdefault(('dem', k), []).append(float(x))
    for r in doc_csv(os.path.join(KQ, 'phep_thu.csv')):
        for k in ('nhieu_lot_qua', 'chi_tiet_con_giu'):
            if r[k] != '': T.setdefault((f"nhieu{r['sigma']}" if r['sigma'] != '0' else 'dem', k), []).append(float(r[k]))
    viet_bang({k: float(np.mean(v)) for k, v in T.items()})


def viet_bang(D):
    so = lambda x: '' if x is None else f'{x:.3f}'; pt = lambda x, n=1: '' if x is None else f'{x * 100:.{n}f}%'
    md = ['# Results: ' + ('Denoise-then-Fuse (NLM → model)' if LOC else 'Direct (model only)'), '', 'Mọi metric đều tính so với ảnh gốc **sạch**. ↑ càng cao càng tốt, ↓ càng thấp càng tốt.', '',
          '| Test set | Pairs | ' + ' | '.join(f"{k} {'↓' if k == 'Nabf' else '↑'}" for k in CHUAN) + ' | ' + ' | '.join(BA.values()) + ' |', '|---|' + '---:|' * 10]
    for s, t, n in (('sach', 'Clean, day + night', 361), ('dem', 'Clean, night', 182), ('nhieu15', 'Noisy night, σ = 15', 182), ('nhieu25', 'Noisy night, σ = 25', 182), ('nhieu50', 'Noisy night, σ = 50', 182)):
        md.append(f'| {t} | {n} | ' + ' | '.join([so(D.get((s, k))) for k in CHUAN] + [pt(D.get((s, k)) if s != 'sach' else None) for k in BA]) + ' |')
    md += ['', '## Metrics', '', '- **VIF, Qabf, SCD, MI, SSIM, Nabf:** metric chuẩn của image fusion, công thức trong `metrics.py`. SSIM và Nabf đã sửa hai lỗi của toolkit gốc nên không so trực tiếp với số trong paper khác.',
           '- **Noise leakage:** fuse cùng một cảnh hai lần với noise khác nhau, đo phần khác biệt còn lại ở output. 0% là khử hết noise.', '- **Detail retention:** xoá chi tiết nhỏ ở input, đo output thay đổi theo bao nhiêu. 100% là giữ hết detail.',
           '- **Person saliency:** xác suất một pixel trên người sáng hơn nền xung quanh. 50% là chìm hẳn vào nền.', '', 'Ba metric cuối do nhóm tự định nghĩa, đo trên ảnh đêm.']
    info, J = load_json(os.path.join(KQ, 'thong_tin.json')), [load_json(p) for p in sorted(glob.glob(os.path.join(ROOT, 'log', '**', 'ket_qua_train.json'), recursive=True))]
    den, n = max(D[s, 'den_kit'] for s in SETS), len(info['anh_loi_nan'])
    K = [('Training hoàn tất (epoch)', bool(J) and all(j['vong'] >= j['vong_du_kien'] for j in J), ' và '.join(f"{j['vong']}/{j['vong_du_kien']}" for j in J)), ('Bước train bị NaN', all(j['buoc_hong'] <= max(5, j['buoc'] // 1000) for j in J), ' và '.join(str(j['buoc_hong']) for j in J)),
         ('Output bị NaN (ảnh)', n == 0, str(n)), ('Pixel bị tô đen sai', den < .01, pt(den, 2)), ('Có dùng ảnh visible (detail retention > 15%)', D['dem', 'chi_tiet_con_giu'] > .15, pt(D['dem', 'chi_tiet_con_giu'], 0)),
         ('Có dùng ảnh infrared (person saliency > 54%)', D['dem', 'nguoi_noi_bat'] > .54, pt(D['dem', 'nguoi_noi_bat'], 0))]
    md += ['', '## Sanity check', '', '| Check | Value | |', '|---|---|---|'] + [f"| {t} | {x} | {'pass' if ok else '**FAIL**'} |" for t, ok, x in K] + ['', f"Params: {info['tham_so'] / 1e6:.2f}M" + (f". Inference: {info['ms_moi_anh']:.0f} ms/image (640×480, {info['gpu']})." if info.get('ms_moi_anh') else '.')]
    with open(os.path.join(KQ, 'RESULTS.md'), 'w', encoding='utf-8', newline='\n') as f: f.write('\n'.join(md) + '\n')
    print('Sanity check: ' + ('pass' if all(ok for _, ok, _ in K) else 'CÓ CHỖ FAIL, xem RESULTS.md')); print(f'-> {os.path.basename(KQ)}/RESULTS.md')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--thu', type=int, default=0, help='chỉ ghép thử chừng này ảnh mỗi phần, không chấm'); ap.add_argument('--denoise', action='store_true', help='lọc nhiễu trước rồi mới đưa vào mô hình'); ap.add_argument('--chi-ghep', action='store_true'); ap.add_argument('--chi-cham', action='store_true')
    a = ap.parse_args()
    if not a.chi_cham: ghep(a.thu)
    if not a.chi_ghep and not a.thu: cham()
