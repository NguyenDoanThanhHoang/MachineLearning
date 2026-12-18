"""Huấn luyện Deno-IF từ đầu trên MSRS:  python train.py
80 vòng, mỗi lô 4 mảnh 128 x 128, Adam 2e-4 giảm dần, nhiễu luyện tập 10-50 hoặc nhiễu nhân: đúng như bài báo. Khác bài báo: học trên MSRS thay vì LLVIP + M3FD (chung một bộ ảnh),
và hai chỗ sửa trong loss.py, model.py để mô hình không bị đen hay nổ số. Không hề dùng ảnh sạch làm đáp án: mô hình tự đoán ảnh sạch từ chính ảnh nhiễu."""
import os
import random
import numpy as np, cv2, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from data import *
from trainer import Trainer, doc_lenh, worker_seed
from model import FusionNet, chan_no_so, rgb2ycbcr
from loss import compute_alpha, low_rank, gradient, anh_chua_cat, ycbcr, nuclear
VONG, LO, MANH = 80, 4, 128


class Anh(Dataset):
    """Phóng hoặc thu ngẫu nhiên, cắt mảnh, rồi thêm nhiễu Gauss HOẶC nhiễu nhân vào cả hai ảnh."""
    def __init__(self): self.n = names('train')
    def __len__(self): return len(self.n)

    @staticmethod
    def nhieu(x):
        x = x.astype(np.float32)
        x = x + np.random.normal(0, random.uniform(10, 50), x.shape) if random.randint(1, 2) == 1 else x * (1 + np.random.normal(0, np.sqrt(random.uniform(0.05, 0.2)), x.shape))
        return np.clip(x, 0, 255).astype(np.uint8)

    def __getitem__(self, i):
        v, ir = read_vi('train', self.n[i]), read_ir('train', self.n[i]); s = max(round(v.shape[1] * random.uniform(0.4, 1.1)), 156)
        v, ir = cv2.resize(v, (s, s)), cv2.resize(ir, (s, s)); r, c = random.randint(0, s - MANH), random.randint(0, s - MANH)
        v, ir = self.nhieu(v[r:r + MANH, c:c + MANH]), self.nhieu(ir[r:r + MANH, c:c + MANH])
        return torch.from_numpy(v.transpose(2, 0, 1).copy()).float() / 255, torch.from_numpy(ir[None].copy()).float() / 255


def doan_sach(x, ka, kg=15):
    e = compute_alpha(x); return low_rank(x, torch.round(e * ka), 2, torch.round(e * kg), 30, k1=12, k2=12)


def main():
    a = doc_lenh(); seed_all(a.seed); torch.backends.cudnn.benchmark = True; cv2.setNumThreads(1); L1 = nn.L1Loss()
    if a.chia == 0 and torch.cuda.get_device_properties(0).total_memory < 7 * 2 ** 30: a.chia = 1
    net = chan_no_so(FusionNet().cuda()); chua_cat = anh_chua_cat(net); opt = torch.optim.Adam(net.parameters(), lr=2e-4); sch = torch.optim.lr_scheduler.ExponentialLR(opt, 0.995)
    dl = DataLoader(Anh(), LO, True, num_workers=a.workers, pin_memory=True, worker_init_fn=worker_seed, persistent_workers=a.workers > 0)
    T = Trainer('Deno-IF', {'model': 'Deno-IF', 'seed': a.seed, 'epochs': VONG, 'batch': LO, 'patch': MANH, 'lr': 2e-4}, [net], [opt], [sch], lambda v, ir: net(vao(v), vao(ir), pre_f=False)[1], a.thu)
    net.train()
    while T.epoch < VONG:
        for VI, IR in dl:
            VI, IR = VI.cuda(non_blocking=True), IR.cuda(non_blocking=True); m = a.chia or len(VI); tong, den = 0.0, 0.0
            with torch.no_grad(): DV, DI = rgb2ycbcr(doan_sach(VI, 200)), doan_sach(IR, 80)          # đích học: ảnh sạch tự đoán
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(VI), m):       # chia lô rồi cộng gradient: đúng bằng tính cả lô một lần
                vi, ir, dv, di = VI[j:j + m], IR[j:j + m], DV[j:j + m], DI[j:j + m]
                net(vi, ir, pre_f=False); f = chua_cat(); fy = ycbcr(f); gv, gi = gradient(dv[:, :1]), gradient(di); mk = (gv.abs() > gi.abs()).float()
                loss = L1(torch.max(dv[:, :1], di), fy[:, :1]) + 1000 * L1(gv * mk + gi * (1 - mk), gradient(fy[:, :1])) + 30 * (L1(dv[:, 1:2], fy[:, 1:2]) + L1(dv[:, 2:3], fy[:, 2:3]))
                if T.epoch: loss = loss + 1e-6 * T.epoch * nuclear(f, MANH // 10, MANH // 10, 2).float()
                loss = loss * (len(vi) / len(VI)); loss.backward(); tong += float(loss.detach()); den += float((f <= 0).float().mean()) * len(vi) / len(VI)
            T.update(tong)
            if T.step % 50 == 0: print(f'  bước {T.step} sai số {np.mean(T.losses[-50:]):.3f} | điểm ảnh đen kịt {den:.1%}', flush=True)
            if a.thu and T.step >= a.thu: break
        sch.step(); T.end_epoch()
        if a.thu: break
    T.finish({'model': net.state_dict()})


if __name__ == '__main__':
    main()
