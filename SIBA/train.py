"""Huấn luyện SIBA từ đầu trên MSRS:  python run.py train SIBA
60 vòng, mỗi lô 4 mảnh 128 x 128, Adam 1e-4, giảm một nửa sau mỗi 25 vòng: đúng như bài báo. Khác bài báo: không học thêm 200 cặp RoadScene (chung một bộ ảnh)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'chung'))
import numpy as np, cv2, torch
from torch.utils.data import DataLoader, Dataset
from common import *
from train_common import Trainer, doc_lenh, worker_seed
from model import SIBA
from loss import JointGrad, Fusionloss
VONG, LO, MANH = 60, 4, 128


class Anh(Dataset):
    """Mỗi lượt cắt ngẫu nhiên một mảnh ở cùng một chỗ trên hai ảnh."""
    def __init__(self): self.n = names('train')
    def __len__(self): return len(self.n)

    def __getitem__(self, i):
        r, c = np.random.randint(10, 480 - 10 - MANH + 1), np.random.randint(10, 640 - 10 - MANH + 1)
        doc = lambda d: torch.from_numpy(cv2.imread(os.path.join(MSRS, 'train', d, self.n[i]), cv2.IMREAD_GRAYSCALE)[r:r + MANH, c:c + MANH] / 255.).float()[None]
        return doc('ir'), doc('vi')


def main():
    a = doc_lenh(); seed_all(a.seed); torch.backends.cudnn.benchmark = True
    net = SIBA().cuda(); opt = torch.optim.Adam(net.parameters(), lr=1e-4); sch = torch.optim.lr_scheduler.StepLR(opt, step_size=25, gamma=0.5); net_giong, sang_net = JointGrad(), Fusionloss()
    dl = DataLoader(Anh(), LO, True, pin_memory=True, num_workers=a.workers, worker_init_fn=worker_seed, persistent_workers=a.workers > 0)
    T = Trainer('SIBA', {'model': 'SIBA', 'seed': a.seed, 'epochs': VONG, 'batch': LO, 'patch': MANH, 'lr': 1e-4}, [net], [opt], [sch], lambda v, ir: net(vao(ir), vao(gray(v))), a.thu)
    net.train()
    while T.epoch < VONG:
        for ir, vi in dl:
            ir, vi = ir.cuda(non_blocking=True), vi.cuda(non_blocking=True)
            opt.zero_grad(); f = net(ir, vi); sang, net_ = sang_net(f, ir, vi)
            loss = 10 * net_giong(f, ir, vi) + 0.1 * sang + net_
            loss.backward(); T.update(loss, clip=0.01)
            if a.thu and T.step >= a.thu: break
        sch.step(); T.end_epoch()
        if a.thu: break
    T.finish({'model': net.state_dict()})


if __name__ == '__main__':
    main()
