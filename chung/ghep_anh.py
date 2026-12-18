"""Ghép ảnh: cho một mô hình chạy trên toàn bộ 907 ảnh thi.
    python chung/ghep_anh.py <tên> [--thu 5]

Tên:  SIBA, RPFNet, Deno-IF, DSPFusion
      loc-roi-SIBA                      lọc nhiễu kiểu cũ trước, rồi đưa vào SIBA
      moc-loc-roi-max                   lọc nhiễu kiểu cũ, rồi ở mỗi điểm lấy ảnh sáng hơn, không có AI
      moc-lay-max                       lấy ảnh sáng hơn, không lọc
      moc-chep-thuong, moc-chep-nhiet   chép y một ảnh: bài hỏng cố ý, để thử xem thước đo có bị lừa không

Ghi vào results/<tên>/ :
      sach, nhieu15, nhieu25, nhieu50   ảnh hợp nhất (xám), dùng để chấm điểm
      mau                               vài ảnh màu cho báo cáo
      phep_thu.csv                      từng ảnh đêm: nhiễu lọt qua, chi tiết còn giữ
      thong_tin.json                    trọng số nào (mã SHA256), số tham số, tốc độ, ảnh lỗi
Chạy lại thì tự làm tiếp phần còn thiếu. Trọng số đổi (huấn luyện lại) thì tự bỏ ảnh cũ, không bao giờ trộn ảnh của hai bản.
"""
import os, sys, csv, time, glob, shutil, hashlib, argparse
import numpy as np, cv2
sys.stdout.reconfigure(encoding='utf-8')
from common import *

SHOW = ['00758N.png', '01004N.png', '01250N.png', '00882N.png']
ap = argparse.ArgumentParser(); ap.add_argument('model', choices=MODELS + HAI_BUOC + MOC)
ap.add_argument('--thu', type=int, default=0, help='chỉ chạy thử vài ảnh mỗi bộ')


def loc_nhieu(y):
    """Lọc nhiễu cổ điển Non-Local Means (2005), không học gì. Tự đoán mức nhiễu từ chính bức ảnh."""
    s = float(np.median(np.abs(cv2.Laplacian(y.astype(np.float32), cv2.CV_32F))) / 0.6745 / np.sqrt(20))
    return cv2.fastNlMeansDenoising(y, None, h=0.9 * s, templateWindowSize=5, searchWindowSize=15) if s > 2 else y


def moc(name):
    def f(rgb, ir):
        y = loc_nhieu(gray(rgb)) if name == 'moc-loc-roi-max' else gray(rgb)
        out = {'moc-chep-nhiet': ir, 'moc-chep-thuong': y}.get(name, np.maximum(ir, y))
        yc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb); yc[..., 0] = out
        return out, cv2.cvtColor(yc, cv2.COLOR_YCrCb2RGB)
    f.so_tham_so, f.co_loi = 0, False
    return f


def hai_buoc(run):
    def f(rgb, ir):
        r = run(cv2.cvtColor(cv2.merge([loc_nhieu(c) for c in cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))]), cv2.COLOR_YCrCb2RGB), ir); f.co_loi = run.co_loi; return r
    f.so_tham_so, f.co_loi = run.so_tham_so, False
    return f


def mo_mang(ten):
    """Mở mô hình đã huấn luyện -> hàm(ảnh thường, ảnh nhiệt) trả về (ảnh ghép xám để chấm, ảnh ghép màu để nhìn), đều uint8.
    Cố ý không kéo giãn tương phản như vài bài báo vẫn làm: mỗi bên kéo một kiểu thì điểm không so được."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, ten)); import model
    mang, f = model.mo(TRONG_SO[ten], 'cuda' if torch.cuda.is_available() else 'cpu')

    def run(rgb, ir):
        with torch.no_grad(): x = f(rgb, ir).float().cpu().numpy() * 255
        hong = ~np.isfinite(x); run.co_loi = bool(hong.any()); x = np.clip(np.round(np.where(hong, 0, x)), 0, 255).astype(np.uint8)
        if x.ndim == 3: c = x.transpose(1, 2, 0); return gray(c), c             # mô hình ra thẳng ảnh màu
        yc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb); yc[..., 0] = x; return x, cv2.cvtColor(yc, cv2.COLOR_YCrCb2RGB)       # mô hình chỉ ghép độ sáng: mượn màu của ảnh thường
    run.so_tham_so = sum(p.numel() for p in mang.parameters()); run.co_loi = False
    return run


def main():
    a = ap.parse_args()
    out = os.path.join(RESULTS, a.model); info_p = os.path.join(out, 'thong_tin.json'); os.makedirs(os.path.join(out, 'mau'), exist_ok=True)
    goc = a.model.replace('loc-roi-', '')
    if a.model in MOC:
        run, w, code = moc(a.model), '', 'khong-co-trong-so'
    else:
        w = TRONG_SO[goc]
        if not os.path.exists(w): sys.exit(f'{a.model}: chưa huấn luyện (không thấy {os.path.relpath(w, ROOT)})')
        run = mo_mang(goc)
        with open(w, 'rb') as g: code = hashlib.sha256(g.read()).hexdigest()
        if a.model in HAI_BUOC: run = hai_buoc(run)
    info = load_json(info_p) if os.path.exists(info_p) else {}
    if info and info.get('sha256') != code:
        print(f'{a.model}: trọng số đã đổi so với lần chạy trước -> bỏ ảnh cũ, chạy lại từ đầu.', flush=True)
        for s in SETS + ['mau']:
            for p in glob.glob(os.path.join(out, s, '*.png')): os.remove(p)
        for f in ('phep_thu.csv', 'diem_tung_anh.csv'):
            if os.path.exists(os.path.join(out, f)): os.remove(os.path.join(out, f))
        info = {}
    info = {'trong_so': os.path.relpath(w, ROOT).replace('\\', '/') if w else '', 'sha256': code, 'tham_so': run.so_tham_so, 'anh_loi_nan': info.get('anh_loi_nan', []), **{k: v for k, v in info.items() if k in ('ms_moi_anh', 'gpu')}}
    save_json(info_p, info)

    def fuse(rgb, ir, label):
        r = run(rgb, ir)
        if run.co_loi: print(f'CẢNH BÁO: {a.model} {label}: có điểm ảnh bị lỗi số, tạm tô đen', flush=True); info['anh_loi_nan'].append(label); save_json(info_p, info)
        return r

    # 1) hợp nhất 361 + 3 x 182 = 907 ảnh
    t0 = time.time()
    for s in SETS:
        d = os.path.join(out, s); os.makedirs(d, exist_ok=True)
        for n in set_names(s)[:a.thu or None]:
            p, pm = os.path.join(d, n), os.path.join(out, 'mau', f'{s}_{n}')
            need_color = n in SHOW and not os.path.exists(pm)
            if os.path.exists(p) and not need_color: continue
            rgb, goc_p = read_test_vi(s, n), os.path.join(RESULTS, goc, s, n)
            if a.model in HAI_BUOC and not need_color and os.path.exists(goc_p) and np.array_equal(loc_nhieu(gray(rgb)), gray(rgb)):
                shutil.copy(goc_p, p); continue          # ảnh vốn đã sạch, không phải lọc -> kết quả y hệt mô hình gốc
            y, c = fuse(rgb, read_ir('test', n), f'{s}/{n}')
            if y.std() < 1: print('CẢNH BÁO: ảnh ra gần như một màu ->', s, n, flush=True)
            tmp = p[:-4] + '.tmp.png'; cv2.imwrite(tmp, y); os.replace(tmp, p)
            if need_color: cv2.imwrite(pm, cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
        print(f'{a.model} | {s}: xong, {time.time() - t0:.0f}s', flush=True)

    # 2) hai phép thử trên 182 ảnh đêm
    f = os.path.join(out, 'phep_thu.csv'); rows = {}
    if os.path.exists(f):
        with open(f, encoding='utf-8') as h: rows = {(r['anh'], int(r['sigma'])): r for r in csv.DictReader(h)}
    with open(f, 'a', newline='', encoding='utf-8') as h:
        wr = csv.DictWriter(h, ['anh', 'sigma', 'nhieu_lot_qua', 'chi_tiet_con_giu'])
        if not rows: wr.writeheader()
        for n in names('test', night_only=True)[:a.thu or None]:
            v, ir, key = read_vi('test', n), read_ir('test', n), int(n[:5])
            mo = cv2.GaussianBlur(v, (0, 0), 1.5)                                # cùng cảnh nhưng bị xoá chi tiết nhỏ
            D = gray(v).astype(np.float64) - gray(mo)                            # D = chính phần chi tiết bị xoá
            for sig in [0] + SIGMAS:
                if (n, sig) in rows: continue
                s = f'nhieu{sig}' if sig else 'sach'
                F1 = cv2.imread(os.path.join(out, s, n), cv2.IMREAD_GRAYSCALE).astype(np.float64)
                r = {'anh': n, 'sigma': sig, 'nhieu_lot_qua': ''}
                if sig:     # chụp "lần hai" cùng cảnh với hạt nhiễu khác: hai ảnh ra lệch nhau bao nhiêu thì nhiễu lọt qua bấy nhiêu
                    v1, v2 = add_noise(v, sig, key), add_noise(v, sig, key + 100000)
                    F2 = fuse(v2, ir, f'{s}-lan2/{n}')[0].astype(np.float64)
                    r['nhieu_lot_qua'] = f'{(F1 - F2).std() / (gray(v1).astype(np.float64) - gray(v2)).std():.6f}'
                Fm = fuse(add_noise(mo, sig, key) if sig else mo, ir, f'{s}-mo/{n}')[0].astype(np.float64)
                r['chi_tiet_con_giu'] = f'{((F1 - Fm) * D).sum() / (D * D).sum():.6f}'
                wr.writerow(r); h.flush(); rows[(n, sig)] = r
    tb = lambda k, sig: np.mean([float(r[k]) for (_, g), r in rows.items() if g == sig])
    print(a.model, '| chi tiết còn giữ:', {g: f'{tb("chi_tiet_con_giu", g):.1%}' for g in [0] + SIGMAS}, '| nhiễu lọt qua:', {g: f'{tb("nhieu_lot_qua", g):.1%}' for g in SIGMAS}, flush=True)

    # 3) tốc độ (ảnh 640x480, tính cả khâu đọc vào/ra GPU)
    if a.model in MODELS and 'ms_moi_anh' not in info and not a.thu:
        import torch
        v, ir = read_vi('test', SHOW[0]), read_ir('test', SHOW[0])
        for _ in range(3): run(v, ir)
        t = time.time()
        for _ in range(20): run(v, ir)
        info['ms_moi_anh'], info['gpu'] = (time.time() - t) / 20 * 1000, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
        save_json(info_p, info)
    print(f'{a.model}: xong, tổng {time.time() - t0:.0f}s | ảnh lỗi NaN: {len(info["anh_loi_nan"])}', flush=True)


if __name__ == '__main__':
    main()
