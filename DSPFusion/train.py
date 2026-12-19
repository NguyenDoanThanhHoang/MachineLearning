"""Huấn luyện DSPFusion từ đầu trên MSRS. Gõ hai lần: lần đầu học giai đoạn 1 rồi dừng để xem kết quả, lần sau học giai đoạn 2.   python train.py
Mỗi giai đoạn 25 vòng x 1.000 bước, AdamW 2e-4 giảm về 1e-6; 15 vòng đầu mỗi lô 4 mảnh 224, 10 vòng sau mỗi lô 3 mảnh 256 (cỡ lô và cỡ mảnh theo cấu hình tác giả công bố).
Số bước bằng một nửa bài báo, vì bộ ảnh cũng nhỏ bằng một nửa (1.083 so với 2.210 cảnh). Khác bài báo:
  (1) Ảnh đáp án là ảnh MSRS gốc. Bài báo dùng ảnh đêm đã được QuadPrior làm sáng; QuadPrior dựa trên Stable Diffusion nên phạm luật "không dùng gì học sẵn".
  (2) Chỉ học lỗi sát đề tài: ảnh thường {sạch, nhiễu}; ảnh nhiệt {sạch, nhiễu, sọc, nhạt màu}. Bỏ mưa, nhoè, loá, sương.
  (3) Nhiễu ảnh thường mạnh 10-50 thay vì 10, cho ngang với Deno-IF; nếu không thì phần thi nhiễu vừa và nặng là không công bằng."""
import os
import math
import numpy as np, cv2, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from data import *
from trainer import Trainer, doc_lenh, worker_seed
from model import tao_mang
from loss import fusion_loss, Contrastive_loss
VONG, BUOC, LO, MANH = 25, 1000, [4, 3], [224, 256]
LOG = os.path.join(ROOT, 'log')


# ------------------------------------------------------------------ làm hỏng ảnh để mô hình tập sửa
def q(x): return np.clip(np.round(x), 0, 255).astype(np.uint8)


def nhieu(x, rng, sigma):
    """Nhiễu Gauss + nhiễu Poisson (lambda 70-90), đúng loại mà bài báo mô tả."""
    lam = rng.uniform(70, 90)
    return q(rng.poisson(x / 255.0 * lam) / lam * 255.0 + rng.normal(0, sigma, x.shape))


def hong_nhiet(ir, kieu, rng):
    if kieu == 'RN': return nhieu(ir, rng, 10)
    if kieu == 'SN':        # sọc dọc + hạt nhiễu thô
        h, w = ir.shape
        n = rng.normal(0, rng.uniform(10, 15), (h // 2, w // 2)) + rng.normal(0, 8, (1, w // 2))
        return q(ir + cv2.resize(n, (w, h), interpolation=cv2.INTER_NEAREST))
    if kieu == 'LC': return q(ir * rng.uniform(0.35, 0.9) + rng.uniform(65, 140))       # nhạt, thiếu tương phản
    return ir


def hong_thuong(v, kieu, rng):
    return nhieu(v, rng, rng.uniform(10, 50)) if kieu == 'RN' else v


KIEU_NHIET, KIEU_THUONG = ['LC', 'Norm', 'RN', 'SN'], ['Norm', 'RN']


class Anh(Dataset):
    def __init__(self, size, contrast): self.n, self.size, self.contrast = names('train'), size, contrast
    def __len__(self): return 2 * len(self.n)

    def __getitem__(self, i):
        rng = np.random.default_rng(torch.randint(0, 2 ** 31, (2,)).tolist())
        s, n, kt, kn = self.size, self.n[i // 2], KIEU_THUONG[i % 2], KIEU_NHIET[rng.integers(4)]
        r, c, aug = rng.integers(480 - s + 1), rng.integers(640 - s + 1), rng.integers(8)

        def cat(x):
            x = np.rot90(x[r:r + s, c:c + s], aug % 4)
            return x[::-1] if aug >= 4 else x

        def ra(x):          # -> 3xHxW uint8
            x = np.repeat(x[..., None], 3, 2) if x.ndim == 2 else x
            return torch.from_numpy(x.transpose(2, 0, 1).copy())
        v, ir = cat(read_vi('train', n)), cat(read_ir('train', n))
        o = {'gt_ir': ra(ir), 'gt_vi': ra(v), 'lq_ir': ra(hong_nhiet(ir, kn, rng)), 'lq_vi': ra(hong_thuong(v, kt, rng))}
        if self.contrast:           # thêm các ảnh hỏng cùng kiểu và khác kiểu, để mạng học phân biệt kiểu hỏng
            khac = rng.choice([k for k in range(len(self.n)) if k != i // 2], 6, replace=False)
            o['pos_ir'] = torch.stack([ra(hong_nhiet(cat(read_ir('train', self.n[k])), kn, rng)) for k in khac[:3]])
            o['pos_vi'] = torch.stack([ra(hong_thuong(cat(read_vi('train', self.n[k])), kt, rng)) for k in khac[3:]])
            neg = [ra(hong_nhiet(ir, k, rng)) for k in KIEU_NHIET if k != kn] + [ra(hong_thuong(v, k, rng)) for k in KIEU_THUONG if k != kt]
            o['neg'] = torch.stack(neg + neg[:2])           # 4 mẫu, lặp lại 2 cho đủ 6, đúng như code đi kèm bài báo
        return o


def vo_tan(size, batch, contrast, workers):
    ld = DataLoader(Anh(size, contrast), batch, True, num_workers=workers, pin_memory=True, drop_last=True, worker_init_fn=worker_seed, persistent_workers=workers > 0)
    while True: yield from ld


def hoc(a, giai_doan, mods, params, tinh_loss, xem_thu):
    """Vòng lặp chung cho cả hai giai đoạn. Trả về Trainer khi đã học xong."""
    vong, buoc = (2, a.thu) if a.thu else (VONG, BUOC); v1 = round(vong * 0.6); n1, n2 = v1 * buoc, (vong - v1) * buoc
    opt = torch.optim.AdamW(params, lr=2e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1.0 if k < n1 else (1e-6 + 0.5 * (2e-4 - 1e-6) * (1 + math.cos(math.pi * min(1.0, (k - n1) / n2)))) / 2e-4)      # giữ 2e-4 rồi giảm dần theo hình cosin
    T = Trainer('DSPFusion', {'model': f'DSPFusion giai doan {giai_doan}', 'seed': a.seed, 'epochs': vong, 'buoc_moi_vong': buoc, 'batch': LO, 'patch': MANH, 'lr': 2e-4}, mods, [opt], [sch], xem_thu, a.thu, f'giai-doan-{giai_doan}')
    it, pha = None, None
    while T.epoch < vong:
        p = 0 if T.epoch < v1 else 1
        if p != pha: del it; pha, it = p, vo_tan(MANH[p], LO[p], giai_doan == 1, a.workers)
        for _ in range(buoc):
            b = {k: x.cuda(non_blocking=True).float() / 255 for k, x in next(it).items()}; B = len(b['lq_ir']); m = a.chia or B; tong = 0.0
            opt.zero_grad(set_to_none=True)
            for j in range(0, B, m):            # chia lô rồi cộng gradient: đúng bằng tính cả lô một lần
                x = {k: t[j:j + m] for k, t in b.items()}; l = tinh_loss(x) * (len(x['lq_ir']) / B); l.backward(); tong += float(l.detach())
            T.update(tong, clip=0.01); sch.step()
        T.end_epoch()
    return T


def main():
    a = doc_lenh(); seed_all(a.seed); torch.backends.cudnn.benchmark = True; cv2.setNumThreads(1); torch.set_float32_matmul_precision('high')
    vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30; a.chia = a.chia or (0 if vram > 30 else 2 if vram > 14 else 1)
    print(f'GPU {vram:.0f} GB -> ' + (f'chia lô, mỗi lần {a.chia} mẫu' if a.chia else 'tính cả lô một lần'), flush=True)
    G, DP, SP, DM, D = tao_mang(); sai_so, doi_chieu = fusion_loss().cuda(), Contrastive_loss().cuda()
    for m in (G, DP, SP, D): m.cuda()
    log = LOG + '_thu' if a.thu else LOG; g1, g2 = (os.path.join(log, f'giai-doan-{k}', 'final.pth') for k in (1, 2))

    # ---------------- giai đoạn 1: học "sửa ảnh + ghép", được xem trước cảnh sạch qua SP
    if not os.path.exists(g1):
        for m in (G, DP, SP): m.train()
        loai = lambda x: DP(x)[1].reshape(len(x), -1); tach = lambda t: list(loai(t.transpose(0, 1).flatten(0, 1)).chunk(t.shape[1]))

        def loss1(x):
            sem = SP(torch.cat([x['gt_ir'], x['gt_vi']], 1)); dA, dB = DP(x['lq_ir'])[0], DP(x['lq_vi'])[0]
            f = G(x['lq_ir'], x['lq_vi'], dA, dB, sem)['fusion']
            c = doi_chieu(loai(x['lq_ir']), loai(x['lq_vi']), tach(x['pos_ir']), tach(x['pos_vi']), tach(x['neg']))
            return sai_so(f, x['gt_ir'], x['gt_vi'])[0]['loss_fusion'] + c

        def xem1(v, ir):
            v, i3 = vao(v), vao(ir).repeat(1, 3, 1, 1); return G(i3, v, DP(i3)[0], DP(v)[0], SP(torch.cat([i3, vao(read_vi('train', '00003N.png'))], 1)))['fusion']
        T = hoc(a, 1, [G, DP, SP], [p for m in (G, DP, SP) for p in m.parameters()], loss1, xem1)
        T.finish({'G': G.state_dict(), 'DP': DP.state_dict(), 'SP': SP.state_dict()}); del T; torch.cuda.empty_cache()
        if not a.thu: return print('Xong giai đoạn 1, dừng ở đây để xem kết quả. Gõ lại đúng lệnh này để học giai đoạn 2.', flush=True)

    # ---------------- giai đoạn 2: khoá các mạng trên, học cách TỰ ĐOÁN cảnh sạch từ ảnh hỏng (bằng khuếch tán)
    c = torch.load(g1, map_location='cpu', weights_only=True)
    for m, k in ((G, 'G'), (DP, 'DP'), (SP, 'SP')): m.load_state_dict(c[k]); m.eval(); m.requires_grad_(False)
    if not os.path.exists(g2):
        seed_all(a.seed + 1); DM.train(); D.train()

        def loss2(x):
            with torch.no_grad(): lq, gt = SP(torch.cat([x['lq_ir'], x['lq_vi']], 1)), SP(torch.cat([x['gt_ir'], x['gt_vi']], 1)); dA, dB = DP(x['lq_ir'])[0], DP(x['lq_vi'])[0]
            doan, _ = D(x['lq_ir'], x['lq_vi'], torch.cat([lq, dA, dB], -1), gt)
            return sai_so(G(x['lq_ir'], x['lq_vi'], dA, dB, doan)['fusion'], x['gt_ir'], x['gt_vi'])[0]['loss_fusion'] + 10 * nn.functional.l1_loss(gt, doan)

        def xem2(v, ir):
            v, i3 = vao(v), vao(ir).repeat(1, 3, 1, 1); dA, dB = DP(i3)[0], DP(v)[0]; D.eval()
            doan = D(i3, v, torch.cat([SP(torch.cat([i3, v], 1)), dA, dB], -1)); D.train(); return G(i3, v, dA, dB, doan)['fusion']
        hoc(a, 2, [DM], list(DM.parameters()), loss2, xem2).finish({'DM': DM.state_dict()})
    torch.save({**c, **torch.load(g2, map_location='cpu', weights_only=True)}, os.path.join(log, 'final.pth'))
    print('XONG DSPFusion -> ' + os.path.relpath(os.path.join(log, 'final.pth'), ROOT), flush=True)


if __name__ == '__main__':
    main()
