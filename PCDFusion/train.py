"""Huấn luyện PCDFusion (NeurIPS 2026) từ đầu trên MSRS:  python train.py
Giữ đúng cấu hình tác giả công bố (configs/train_config.yaml):
  200 vòng, lô 16, mảnh 256x256, AdamW lr=2e-4 -> 1e-6 (cosine theo bước), weight_decay=1e-4, grad_clip=1.0, AMP (bf16), 0% pretrained."""
import os, sys, math
import numpy as np, cv2, torch
from torch.utils.data import DataLoader, Dataset
from data import *
from trainer import Trainer, doc_lenh, worker_seed
from model import tao_mang, _pad_to_multiple, _unpad
from loss import LossCalculator, FusionLossWeights

VONG, BATCH, CROP, LR = 200, 16, 256, 2e-4
LOG = os.path.join(ROOT, 'log')


class AnhMSRS(Dataset):
    """Đọc 1.083 cặp MSRS/train, nạp sẵn vào RAM (~1,3 GB) khi học thật để GPU không phải chờ ổ đĩa."""
    def __init__(self, preload=True):
        self.ns = names('train')
        assert len(self.ns) == 1083, f'MSRS train phải có 1083 cặp, thấy {len(self.ns)}'
        self.cache = [(read_ir('train', n), read_vi('train', n)) for n in self.ns] if preload else None

    def __len__(self):
        return len(self.ns)

    def __getitem__(self, i):
        ir, vi = self.cache[i] if self.cache is not None else (read_ir('train', self.ns[i]), read_vi('train', self.ns[i]))
        h, w = ir.shape
        r = int(np.random.randint(0, h - CROP + 1))
        c = int(np.random.randint(0, w - CROP + 1))
        ir = ir[r:r + CROP, c:c + CROP]
        vi = vi[r:r + CROP, c:c + CROP]
        if np.random.rand() < 0.5:
            ir, vi = ir[:, ::-1], vi[:, ::-1]
        if np.random.rand() < 0.5:
            ir, vi = ir[::-1, :], vi[::-1, :]
        t_ir = torch.from_numpy(ir.astype(np.float32).copy())[None] / 255.0
        t_vi = torch.from_numpy(vi.transpose(2, 0, 1).astype(np.float32).copy()) / 255.0
        return t_ir, t_vi


def main():
    a = doc_lenh()
    seed_all(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision('high')
    cv2.setNumThreads(1)

    vong = 3 if a.thu else VONG
    batch = 1 if (a.thu and dev == 'cpu') else BATCH
    ds = AnhMSRS(preload=(dev == 'cuda' or not a.thu))
    nw = 0 if dev == 'cpu' else a.workers
    dl = DataLoader(ds, batch, shuffle=True, drop_last=True, num_workers=nw,
                    pin_memory=(dev == 'cuda'), worker_init_fn=worker_seed, persistent_workers=(nw > 0))
    steps_per_ep = min(a.thu, len(dl)) if a.thu else len(dl)
    total_steps = max(1, vong * steps_per_ep)

    net = tao_mang().to(dev)
    criterion = LossCalculator(FusionLossWeights(lambda_prop=8.0, lambda_ctx=0.10, lambda_str=20.0, lambda_ctx_keep=0.25)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, betas=(0.9, 0.999), weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)
    cfg = {'model': 'PCDFusion', 'seed': a.seed, 'epochs': vong, 'batch': batch, 'patch': CROP, 'lr': LR}

    def xem_thu(v, ir):
        vi_t, ir_t = vao(v, dev), vao(ir, dev)
        vp, phw = _pad_to_multiple(vi_t, 32)
        ip, _ = _pad_to_multiple(ir_t, 32)
        return _unpad(net(vp, ip, return_rgb=False, return_aux=False), phw)

    T = Trainer('PCDFusion', cfg, [net], [opt], [sch], xem_thu, a.thu)
    net.train()
    use_amp = (dev == 'cuda')

    while T.epoch < vong:
        step_ep = 0
        for ir, vi in dl:
            ir, vi = ir.to(dev, non_blocking=True), vi.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                y_hat, aux = net(vi, ir, return_rgb=False, return_aux=True)
                loss, _, _ = criterion.generator_total_loss(x_hat=y_hat, x_vis=vi, x_ir=ir, aux=aux)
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
