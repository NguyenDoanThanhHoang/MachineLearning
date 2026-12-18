"""Chấm điểm và viết bảng điểm:  python run.py danh-gia  hoặc  python run.py bang-diem

Ảnh ghép LUÔN được so với ảnh gốc SẠCH: mô hình nào chép nhiễu sang thì bị trừ điểm.
Mô hình nào không có ảnh ghép trong máy (ví dụ vừa tải repo về) thì dùng lại điểm từng ảnh đã chấm sẵn.
Ghi ra results/ :
    BANG_DIEM.md               bảng để đọc
    <tên>/diem_tung_anh.csv    điểm của từng ảnh, ai cũng kiểm lại được
    so_sanh_cap.csv            so từng cặp: hơn kém bao nhiêu, thắng trên bao nhiêu % số ảnh, có chắc không
    tong_hop.json              điểm trung bình và khoảng tin cậy 95%
"""
import os, sys, csv, glob, itertools
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "1")      # mỗi tiến trình một luồng: nhanh hơn và đỡ tốn RAM
import numpy as np, cv2
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import metrics

CHUAN = ['VIF', 'Qabf', 'SCD', 'MI', 'SSIM', 'Nabf']                        # 6 thước đo chuẩn trong ngành
BA = ['nhieu_lot_qua', 'chi_tiet_con_giu', 'nguoi_noi_bat']                 # 3 phép thử trả lời thẳng câu hỏi nghiên cứu
THAP_LA_TOT = {'Nabf', 'nhieu_lot_qua'}
CHEP = ['moc-chep-thuong', 'moc-chep-nhiet']                                # hai bài hỏng cố ý, để thử thước đo
TEN = {'nhieu_lot_qua': 'Nhiễu lọt qua', 'chi_tiet_con_giu': 'Chi tiết còn giữ', 'nguoi_noi_bat': 'Người nổi bật',
       'sach': 'Ảnh sạch (361 cặp)', 'sach_dem': 'Ảnh sạch, chỉ ban đêm (182 cặp)', 'nhieu15': 'Nhiễu nhẹ, σ = 15 (182 cặp)', 'nhieu25': 'Nhiễu vừa, σ = 25 (182 cặp)', 'nhieu50': 'Nhiễu nặng, σ = 50 (182 cặp)',
       'loc-roi-SIBA': 'Lọc nhiễu trước, rồi SIBA', 'moc-loc-roi-max': 'Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI)', 'moc-lay-max': 'Lấy ảnh sáng hơn, không lọc (không AI)', 'moc-chep-thuong': 'Chép y ảnh thường', 'moc-chep-nhiet': 'Chép y ảnh nhiệt'}
BAI_BAO = {'SIBA': (1.064, .718, 1.708), 'RPFNet': (.793, .447, 1.482), 'Deno-IF': (0.827, 0.56, 1.788), 'DSPFusion': (1.022, 0.631, 1.305)}      # VIF, Qabf, SCD trên 361 ảnh sạch khi ta chấm trọng số mà các bài báo công bố
so = lambda x, n=3: f'{x:.{n}f}'.replace('.', ','); pt = lambda x, n=0: f'{x * 100:.{n}f}%'.replace('.', ',')


# ------------------------------------------------------------------ chấm từng ảnh
def one(job):
    cv2.setNumThreads(1)
    m, s, n = job
    F = cv2.imread(os.path.join(RESULTS, m, s, n), cv2.IMREAD_GRAYSCALE)
    v, ir = gray(read_vi('test', n)), read_ir('test', n)
    r = metrics.all_metrics(F, ir, v)
    vung = metrics.vung_nguoi(cv2.imread(os.path.join(MSRS, 'test', 'Segmentation_labels', n), cv2.IMREAD_UNCHANGED))
    r['nguoi_noi_bat'] = metrics.nguoi_noi_bat(F, *vung) if vung else ''
    nguon = np.maximum(ir, gray(read_test_vi(s, n)))
    r['den_kit'] = float(((F <= 1) & (nguon > 30)).mean())       # điểm đáng ra phải sáng mà bị tô đen
    return s, n, r


def cham(ms):
    from concurrent.futures import ProcessPoolExecutor
    for m in ms:
        base = os.path.join(RESULTS, m); out = os.path.join(base, 'diem_tung_anh.csv')
        if not any(glob.glob(os.path.join(base, s, '*.png')) for s in SETS): continue          # không có ảnh: dùng điểm đã chấm sẵn
        pngs = {(s, n): os.path.join(base, s, n) for s in SETS for n in set_names(s)}
        thieu = [k for k, p in pngs.items() if not os.path.exists(p)]
        if thieu: print(f'{m}: THIẾU {len(thieu)}/{len(pngs)} ảnh -> chưa chấm. Chạy lại: python run.py danh-gia {m}', flush=True); continue
        if os.path.exists(out) and os.path.getmtime(out) > max(os.path.getmtime(p) for p in pngs.values()): continue
        with ProcessPoolExecutor(so_tien_trinh()) as ex:
            rows = [{'bo': s, 'anh': n, **r} for s, n, r in ex.map(one, [(m, s, n) for s, n in pngs], chunksize=8)]
        with open(out + '.tmp', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
        os.replace(out + '.tmp', out)
        print(f'{m}: đã chấm {len(rows)} ảnh', flush=True)


# ------------------------------------------------------------------ gom lại
def doc_csv(p):
    with open(p, encoding='utf-8') as f: return list(csv.DictReader(f))


def nap(m):
    """-> {(bộ, thước đo): {ảnh: điểm}}"""
    T = {}
    for r in doc_csv(os.path.join(RESULTS, m, 'diem_tung_anh.csv')):
        for k, x in r.items():
            if k in ('bo', 'anh') or x == '': continue
            T.setdefault((r['bo'], k), {})[r['anh']] = float(x)
            if r['bo'] == 'sach' and r['anh'][5] == 'N': T.setdefault(('sach_dem', k), {})[r['anh']] = float(x)
    p = os.path.join(RESULTS, m, 'phep_thu.csv')
    for r in doc_csv(p) if os.path.exists(p) else []:
        s = f"nhieu{r['sigma']}" if r['sigma'] != '0' else 'sach_dem'
        for k in ('nhieu_lot_qua', 'chi_tiet_con_giu'):
            if r[k] != '': T.setdefault((s, k), {})[r['anh']] = float(r[k])
    return T


def khoang(x, rng):
    x = np.asarray(x); b = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def so_cap(D, ms):
    """Wilcoxon theo cặp ảnh, hiệu chỉnh Holm cho toàn bộ các phép so. 'Hơn thật' = p < 0,05 VÀ thắng trên ít nhất 60% số ảnh."""
    from scipy.stats import wilcoxon
    R = []
    for s, k in [(s, k) for s in SETS for k in CHUAN + BA]:
        for a, b in itertools.combinations(ms, 2):
            A, B = D[a].get((s, k), {}), D[b].get((s, k), {}); im = sorted(set(A) & set(B))
            if len(im) < 20: continue
            d = np.array([A[i] - B[i] for i in im]) * (-1 if k in THAP_LA_TOT else 1)
            if np.all(d == 0): continue
            R.append({'bo': s, 'thuoc_do': k, 'A': a, 'B': b, 'so_anh': len(im), 'A_hon_B': float(d.mean()), 'ty_le_A_thang': float((d > 0).mean()), 'p': float(wilcoxon(d).pvalue)})
    run = 0.0
    for i, r in enumerate(sorted(R, key=lambda r: r['p'])):
        run = max(run, min(1.0, r['p'] * (len(R) - i))); r['p_holm'] = run
        w = r['ty_le_A_thang']; r['ket_luan'] = f"{r['A']} hơn" if run < .05 and w >= .6 and r['A_hon_B'] > 0 else f"{r['B']} hơn" if run < .05 and w <= .4 and r['A_hon_B'] < 0 else 'ngang nhau'
    return R


# ------------------------------------------------------------------ viết bảng
def bang(S, ms, cot):
    """cot = [(bộ ảnh, thước đo, tên cột)]. Chữ đậm = tốt nhất, không tính hai bài chép y nguyên."""
    L = ['| Cách làm | ' + ' | '.join(f"{t} {'↓' if k in THAP_LA_TOT else '↑'}" for _, k, t in cot) + ' |', '|---|' + '---:|' * len(cot)]
    lay = lambda m, s, k: S[m].get(s, {}).get(k, {}).get('tb'); ghi = lambda k, x: pt(x, 1) if k in BA else so(x)
    tot = {(s, k): (min if k in THAP_LA_TOT else max)(x for m in ms if m not in CHEP and (x := lay(m, s, k)) is not None) for s, k, _ in cot}
    for m in ms:
        o = [(k, lay(m, s, k), tot[s, k]) for s, k, _ in cot]
        L.append(f'| {TEN.get(m, m)} | ' + ' | '.join('' if x is None else f'**{ghi(k, x)}**' if m not in CHEP and ghi(k, x) == ghi(k, t) else ghi(k, x) for k, x, t in o) + ' |')
    return '\n'.join(L)


def bang_cap(R, ms):
    """So từng cặp ở mức nhiễu vừa."""
    K = BA + ['VIF']; L = ['| So | ' + ' | '.join(TEN.get(k, k) for k in K) + ' |', '|---|' + '---|' * len(K)]; T = {(r['A'], r['B'], r['thuoc_do']): r for r in R if r['bo'] == 'nhieu25'}
    for a, b in itertools.combinations(ms, 2):
        o = [T.get((a, b, k)) for k in K]
        L.append(f'| {TEN.get(a, a)} – {TEN.get(b, b)} | ' + ' | '.join('' if r is None else 'ngang nhau' if r['ket_luan'] == 'ngang nhau' else f"{TEN.get(x := r['ket_luan'][:-4], x)} hơn ({pt(max(r['ty_le_A_thang'], 1 - r['ty_le_A_thang']))})" for r in o) + ' |')
    return '\n'.join(L)


def kiem_hong(S, info):
    """Mô hình có hỏng không? Mỗi dòng một phép kiểm, mỗi cột một mô hình, trượt thì in đậm. -> (bảng, các mô hình trượt)"""
    tb = lambda m, s, k: S.get(m, {}).get(s, {}).get(k, {}).get('tb'); nen = tb('moc-chep-thuong', 'sach_dem', 'nguoi_noi_bat') or .4
    ms, B, hong = [m for m in MODELS if m in S], {}, set()

    def ghi(ten, m, dat, t):
        B.setdefault(ten, {})[m] = t if dat else f'**{t}**'
        if not dat: hong.add(m)
    for m in ms:
        ds = [os.path.join(ROOT, m, 'log', x) for x in (('giai-doan-1', 'giai-doan-2') if m == 'DSPFusion' else ('',))]; J = [load_json(q) for d in ds if os.path.exists(q := os.path.join(d, 'ket_qua_train.json'))]
        ghi('Học đủ số vòng', m, len(J) == len(ds) and all(j['vong'] >= j['vong_du_kien'] for j in J), ' và '.join(f"{j['vong']}/{j['vong_du_kien']}" for j in J) or 'không thấy nhật ký')
        ghi('Số bước bị loạn số', m, all(j['buoc_hong'] <= max(5, j['buoc'] // 1000) for j in J), ' và '.join(str(j['buoc_hong']) for j in J))
        L = [np.array([float(r['loss']) for r in doc_csv(os.path.join(d, 'nhat_ky.csv'))]) for d in ds[:len(J)]]; L = [(x[:max(1, len(x) // 10)].mean(), x[-max(1, len(x) // 10):].mean()) for x in L]
        ghi('Sai số, từ 10% vòng đầu tới 10% vòng cuối', m, all(b < a for a, b in L), ' và '.join(f'{so(a)} → {so(b)}' for a, b in L))
        n = len(info[m].get('anh_loi_nan', [])); ghi('Số ảnh bị lỗi', m, n == 0, str(n))
        x = max(tb(m, s, 'den_kit') for s in SETS); ghi('Điểm ảnh bị tô đen oan', m, x < .01, pt(x, 2))
        x = tb(m, 'sach_dem', 'chi_tiet_con_giu'); ghi('Có dùng ảnh thường không? Chi tiết còn giữ', m, x > .15, pt(x))
        x = tb(m, 'sach_dem', 'nguoi_noi_bat'); ghi(f'Có dùng ảnh nhiệt không? Người nổi bật (riêng ảnh thường chỉ {pt(nen)})', m, x > nen + .15, pt(x))
        if m in ('Deno-IF', 'DSPFusion'): x = tb(m, 'nhieu25', 'nhieu_lot_qua'); ghi('Có khử nhiễu không? Nhiễu vừa lọt qua', m, x < .5, pt(x))
        K = [(tb(m, 'sach', k), b) for k, b in zip(('VIF', 'Qabf', 'SCD'), BAI_BAO[m])]
        ghi('VIF / Qabf / SCD trên ảnh sạch', m, m == 'DSPFusion' or all(a >= .85 * b for a, b in K), ' / '.join(so(a) for a, _ in K))      # DSPFusion của bài báo học trên ảnh đã làm sáng: chỉ để tham khảo
        ghi('Như trên, với trọng số bài báo công bố', m, True, ' / '.join(so(b) for _, b in K))
        ghi('Số tham số', m, True, f"{info[m].get('tham_so', 0):,}".replace(',', '.')); ghi('Thời gian ghép một ảnh', m, True, f"{info[m]['ms_moi_anh']:.0f} ms ({info[m]['gpu']})" if info[m].get('ms_moi_anh') else '')
    B['**Kết luận**'] = {m: '**cần xem lại**' if m in hong else '**đạt**' for m in ms}
    return '\n'.join(['| | ' + ' | '.join(ms) + ' |', '|---|' + '---|' * len(ms)] + [f'| {t} | ' + ' | '.join(o.get(m, '') for m in ms) + ' |' for t, o in B.items()]), sorted(hong)


def main():
    base = RESULTS; ms = [m for m in MODELS + HAI_BUOC + MOC if os.path.isdir(os.path.join(base, m))]
    cham(ms)
    ms = [m for m in ms if os.path.exists(os.path.join(base, m, 'diem_tung_anh.csv'))]
    if not ms: sys.exit('Chưa có điểm nào. Chạy trước: python run.py danh-gia')
    D, rng, S = {m: nap(m) for m in ms}, np.random.default_rng(0), {}
    for m in ms:
        S[m] = {}
        for (s, k), v in D[m].items():
            x = list(v.values()); S[m].setdefault(s, {})[k] = {'tb': float(np.mean(x)), 'ci95': khoang(x, rng), 'so_anh': len(x)}
    info = {m: load_json(p) if os.path.exists(p := os.path.join(base, m, 'thong_tin.json')) else {} for m in ms}
    R = so_cap(D, [m for m in ms if not m.startswith('moc-') or m == 'moc-loc-roi-max'])
    save_json(os.path.join(base, 'tong_hop.json'), {'diem': S, 'thong_tin': info})
    if R:
        with open(os.path.join(base, 'so_sanh_cap.csv'), 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows(R)
    chinh = [m for m in ms if m in MODELS + HAI_BUOC]; B, hong = kiem_hong(S, info); chua = [m for m in MODELS if m not in ms]
    md = ['# Bảng điểm', '',
          'Mũi tên ↑ là cao thì tốt, ↓ là thấp thì tốt. **Chữ đậm** là tốt nhất, không tính hai dòng "chép y", vốn là bài hỏng cố ý để thử thước đo. Cách chấm: [README.md](README.md).', '',
          '## 1. Tóm tắt', '', 'Ba cột phần trăm đo ở mức nhiễu vừa.', '', bang(S, [m for m in ms if m in chinh or m == 'moc-loc-roi-max'], [('nhieu25', k, TEN[k]) for k in BA] + [(s, 'VIF', t) for s, t in zip(SETS[1:], ('VIF nhiễu nhẹ', 'vừa', 'nặng'))]), '',
          '## 2. Ba phép thử trả lời câu hỏi của đồ án (ảnh đêm)']
    for s in ['sach_dem'] + SETS[1:]: md += ['', f'**{TEN[s]}**', '', bang(S, ms, [(s, k, TEN[k]) for k in (BA if s != 'sach_dem' else BA[1:])])]
    md += ['', '## 3. Sáu thước đo chuẩn']
    for s in SETS: md += ['', f'**{TEN[s]}**', '', bang(S, ms, [(s, k, k) for k in CHUAN])]
    md += ['', '## 4. Ai hơn ai, có chắc không? (nhiễu vừa)', '', 'Chỉ ghi "hơn" khi thắng trên ít nhất 60% số ảnh và khác biệt không phải do may rủi (Wilcoxon, hiệu chỉnh Holm, p < 0,05). Trong ngoặc là tỷ lệ ảnh thắng. Đủ mọi mức nhiễu và thước đo: so_sanh_cap.csv.', '', bang_cap(R, chinh), '',
           '## 5. Mô hình có hỏng không?', '', 'Ô in đậm là trượt. Khi đó: xoá thư mục `log/` của mô hình rồi huấn luyện lại với khởi đầu khác, ví dụ `python SIBA/train.py --seed 1`.', '', B]
    if chua: md += ['', f'Chưa huấn luyện: {", ".join(chua)}.']
    with open(os.path.join(base, 'BANG_DIEM.md'), 'w', encoding='utf-8', newline='\n') as f: f.write('\n'.join(md) + '\n')
    for m in MODELS: print(f'{m}: ' + ('chưa huấn luyện' if m in chua else 'CẦN XEM LẠI, xem mục 5 của bảng điểm' if m in hong else 'đạt'))
    print('-> results/BANG_DIEM.md')


if __name__ == '__main__':
    main()
