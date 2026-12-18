"""Huấn luyện RPFNet từ đầu trên MSRS:  python run.py train RPFNet
100 vòng, mỗi lô 16 trong 3.383 mảnh 128 x 128, Adam 1e-3, giảm một nửa ở vòng 20, 40, 60, 80: đúng như bài báo. Khác bài báo: mảnh cắt từ MSRS thay vì FLIR (chung một bộ ảnh)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'chung'))
import numpy as np, torch
from torch.utils.data import DataLoader, TensorDataset
from common import *
from train_common import Trainer, doc_lenh
from model import FusionNetwork, AuxiliaryDecoder
from loss import M_v, IVIFLoss, SaliencySelfsupervisedLoss, FCR
VONG, LO, MANH, SO_MANH = 100, 16, 128, 3383


def cat_manh(seed):
    rng, nm, I, V = np.random.default_rng([SO_MANH, seed]), names('train'), [], []
    for k in range(SO_MANH):
        n = nm[k % len(nm)]; ir, y = read_ir('train', n), gray(read_vi('train', n)); r, c = rng.integers(0, 480 - MANH + 1), rng.integers(0, 640 - MANH + 1)
        I.append(ir[r:r + MANH, c:c + MANH]); V.append(y[r:r + MANH, c:c + MANH])
    return TensorDataset(*(torch.from_numpy(np.stack(x)[:, None]) for x in (I, V)))


def main():
    a = doc_lenh(); seed_all(a.seed); torch.backends.cudnn.benchmark = True
    giong, noi_bat, tach = IVIFLoss(), SaliencySelfsupervisedLoss(), FCR()
    net, aux = FusionNetwork().cuda(), AuxiliaryDecoder().cuda(); o1, o2 = torch.optim.Adam(net.parameters(), lr=1e-3), torch.optim.Adam(aux.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.MultiStepLR(o1, [20, 40, 60, 80], gamma=0.5); dl = DataLoader(cat_manh(a.seed), LO, True)
    T = Trainer('RPFNet', {'model': 'RPFNet', 'seed': a.seed, 'epochs': VONG, 'batch': LO, 'patch': MANH, 'n_crops': SO_MANH, 'lr': 1e-3}, [net, aux], [o1, o2], [sch], lambda v, ir: net.train()(vao(gray(v)), vao(ir))[0], a.thu)      # train(): xem model.py
    net.train(); aux.train()
    while T.epoch < VONG:
        for ir, vi in dl:
            ir, vi = ir.cuda().float() / 255, vi.cuda().float() / 255
            f, dac_trung, _ = net(vi, ir)
            loss = tach(M_v(ir, vi), f, ir, vi) + 5 * giong(f, ir, vi) + noi_bat(aux(dac_trung), ir, vi)
            o1.zero_grad(); o2.zero_grad(); loss.backward(); T.update(loss)
            if a.thu and T.step >= a.thu: break
        sch.step(); T.end_epoch()
        if a.thu: break
    T.finish({'model': net.state_dict()})


if __name__ == '__main__':
    main()
