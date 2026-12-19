"""Huấn luyện MODULE (NeurIPS 2026) từ đầu trên MSRS:  python train.py
Kiến trúc, hàm mất mát, lô 24, mảnh 64x64, Adam lr=1e-3, MultiStepLR [15000, 25000] gamma=0.1, K=3 vòng lặp mở phẳng: đúng như Meskend/MODULE.
Khác bài gốc (vì công bằng với Deno-IF & DSPFusion trên cùng MSRS):
  (1) Học trên đủ 1.083 cặp MSRS (bài dùng 800 cặp); đặt 900 vòng x 45 bước = 40.500 bước (ngang 1.200 x 33 = 39.600 bước trong code tác giả).
  (2) Nhiễu ảnh thường Gauss sigma 10-50 (75% nhiễu, 25% sạch); ảnh nhiệt 50% sạch / 25% nhiễu Gauss 5-30 / 25% sọc. Bỏ nhoè và giảm sáng giả.
  (3) Tối ưu tương đương toán học: bật lại cuDNN, tính Di/Dv 1 lần mỗi bước thay vì 3 lần, và dùng bf16 cho khối mạng (giữ bước giải tích + loss ở fp32)."""
import os, sys
import numpy as np, cv2, torch
from torch.utils.data import DataLoader, Dataset
from data import *
from trainer import Trainer, doc_lenh, worker_seed
from model import tao_mang
from loss import MODULELoss

VONG, BATCH, PATCH, LR = 900, 24, 64, 1e-3
MILESTONES = [15000, 25000]
LOG = os.path.join(ROOT, 'log')


def _clip_u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def hong_vis(vi, rng):
    if rng.random() < 0.25:
        return vi
    sig = rng.uniform(10.0, 50.0)
    return _clip_u8(vi.astype(np.float32) + rng.normal(0.0, sig, vi.shape))


def hong_ir(ir, rng):
    p = rng.random()
    if p < 0.50:
        return ir
    if p < 0.75:
        sig = rng.uniform(5.0, 30.0)
        return _clip_u8(ir.astype(np.float32) + rng.normal(0.0, sig, ir.shape))
    # Nhiễu sọc + hạt nhẹ trên ảnh nhiệt
    h, w = ir.shape
    stripe = rng.normal(0.0, rng.uniform(8.0, 15.0), (1, w))
    gauss = rng.normal(0.0, rng.uniform(5.0, 12.0), (h, w))
    return _clip_u8(ir.astype(np.float32) + stripe + gauss)


class AnhMODULE(Dataset):
    def __init__(self, preload=True):
        self.ns = names('train')
        assert len(self.ns) == 1083, f'MSRS train phải có 1083 cặp, thấy {len(self.ns)}'
        self.cache = [(read_ir('train', n), read_vi('train', n)) for n in self.ns] if preload else None

    def __len__(self):
        return len(self.ns)

    def __getitem__(self, i):
        rng = np.random.default_rng(torch.randint(0, 2 ** 31, (2,)).tolist())
        ir, vi = self.cache[i] if self.cache is not None else (read_ir('train', self.ns[i]), read_vi('train', self.ns[i]))
        h, w = ir.shape
        r = int(rng.integers(0, h - PATCH + 1))
        c = int(rng.integers(0, w - PATCH + 1))
        aug = int(rng.integers(0, 8))

        def cat_aug(x):
            x = np.rot90(x[r:r + PATCH, c:c + PATCH], aug % 4)
            return x[::-1] if aug >= 4 else x

        hi_ir, hi_vi = cat_aug(ir), cat_aug(vi)
        lo_ir, lo_vi = hong_ir(hi_ir, rng), hong_vis(hi_vi, rng)

        to_ir = lambda x: torch.from_numpy(x.astype(np.float32).copy())[None] / 255.0
        to_vi = lambda x: torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32).copy()) / 255.0
        return to_ir(lo_ir), to_vi(lo_vi), to_ir(hi_ir), to_vi(hi_vi)


def main():
    a = doc_lenh()
    seed_all(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision('high')
    cv2.setNumThreads(1)

    vong = 3 if a.thu else VONG
    batch = 2 if (a.thu and dev == 'cpu') else BATCH
    ds = AnhMODULE(preload=(dev == 'cuda' or not a.thu))
    nw = 0 if dev == 'cpu' else a.workers
    dl = DataLoader(ds, batch, shuffle=True, drop_last=True, num_workers=nw,
                    pin_memory=(dev == 'cuda'), worker_init_fn=worker_seed, persistent_workers=(nw > 0))

    net = tao_mang().to(dev)
    criterion = MODULELoss().to(dev)
    opt = torch.optim.Adam(list(net.parameters()), lr=LR, betas=(0.9, 0.999), weight_decay=0.0)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=MILESTONES, gamma=0.1)
    cfg = {'model': 'MODULE', 'seed': a.seed, 'epochs': vong, 'batch': batch, 'patch': PATCH, 'lr': LR, 'milestones': MILESTONES}

    def xem_thu(v, ir):
        return net.infer(vao(ir, dev), vao(v, dev))

    T = Trainer('MODULE', cfg, [net], [opt], [sch], xem_thu, a.thu)
    net.train()
    use_bf16 = (dev == 'cuda')

    while T.epoch < vong:
        step_ep = 0
        for lo_ir, lo_vi, hi_ir, hi_vi in dl:
            lo_ir = lo_ir.to(dev, non_blocking=True)
            lo_vi = lo_vi.to(dev, non_blocking=True)
            hi_ir = hi_ir.to(dev, non_blocking=True)
            hi_vi = hi_vi.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            stages = net.forward_stages(lo_ir, lo_vi, use_bf16=use_bf16)
            loss = criterion(stages, hi_ir, hi_vi)
            loss.backward()
            T.update(loss.detach(), clip=1.0)
            sch.step()
            step_ep += 1
            if a.thu and step_ep >= a.thu:
                break
        T.end_epoch()

    T.finish({'model': net.state_dict()})


if __name__ == '__main__':
    main()
