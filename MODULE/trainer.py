"""Phần khung của việc huấn luyện: lưu sau mỗi vòng, học tiếp khi bị ngắt, chặn lỗi số, ghi nhật ký, lưu ảnh xem thử, vẽ biểu đồ. Mọi thứ ghi vào log/."""
import os, sys, time, csv, math, random, shutil, argparse
import numpy as np, cv2, torch
from data import ROOT, save_json, read_vi, read_ir, add_noise, gray
sys.stdout.reconfigure(encoding='utf-8')
XEM_THU = '00003N.png'        # một ảnh đêm trong bộ để HỌC (không dùng ảnh thi để theo dõi)


def doc_lenh():
    ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=0, help='khởi đầu ngẫu nhiên')
    ap.add_argument('--workers', type=int, default=4, help='số tiến trình đọc ảnh, máy thiếu RAM thì đặt 0'); ap.add_argument('--thu', type=int, default=0, help='chỉ học thử chừng này bước, ghi vào log_thu/ rồi thôi')
    ap.add_argument('--chia', type=int, default=0, help='chia nhỏ mỗi lô cho đỡ tốn bộ nhớ GPU, kết quả như nhau (chỉ Deno-IF, DSPFusion). 0 = tự chọn')
    return ap.parse_args()


class Trainer:

    def __init__(self, name, cfg, modules, optimizers, schedulers=(), xem_thu=None, thu=0, phan=''):
        self.name, self.cfg, self.modules, self.opts, self.scheds, self.xem_thu = ' '.join(filter(None, (name, phan))), cfg, modules, optimizers, schedulers, xem_thu
        self.dir = os.path.join(ROOT, 'log_thu' if thu else 'log', phan); os.makedirs(self.dir, exist_ok=True)
        self.ckpt, self.epoch, self.step, self.sec, self.bad = os.path.join(self.dir, 'dang_chay.pth'), 0, 0, 0.0, 0
        self.params = [p for o in optimizers for g in o.param_groups for p in g['params']]
        if os.path.exists(os.path.join(self.dir, 'final.pth')): print(f'{self.name} đã huấn luyện xong từ trước. Muốn làm lại thì xoá thư mục {self.dir}'); sys.exit(0)
        c = self._doc_checkpoint()
        if c:
            if c['cfg'] != cfg: sys.exit(f'Cấu hình khác lần chạy trước.\n  cũ: {c["cfg"]}\n  mới: {cfg}\nXoá {self.dir} nếu muốn học lại từ đầu.')
            for m, s in zip(modules, c['modules']): m.load_state_dict(s)
            for o, s in zip(optimizers, c['opts']): o.load_state_dict(s)
            for o, s in zip(schedulers, c['scheds']): o.load_state_dict(s)
            self.epoch, self.step, self.sec, self.bad = c['epoch'], c['step'], c['sec'], c.get('bad', 0)
            random.setstate(c['rng'][0]); np.random.set_state(c['rng'][1]); torch.set_rng_state(c['rng'][2])
            if torch.cuda.is_available() and len(c['rng']) > 3: torch.cuda.set_rng_state(c['rng'][3])
            print(f'Học tiếp {self.name} từ hết vòng {self.epoch}/{cfg["epochs"]}', flush=True)
        else: save_json(os.path.join(self.dir, 'cau_hinh.json'), {**cfg, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})
        self.t, self.losses = time.time(), []

    def _doc_checkpoint(self):
        for p in (self.ckpt, self.ckpt[:-4] + '_truoc.pth'):
            if os.path.exists(p):
                try: return torch.load(p, map_location='cpu', weights_only=False)        # file do chính mình lưu
                except Exception as e: print(f'CẢNH BÁO: {os.path.basename(p)} bị hỏng ({type(e).__name__}), thử bản trước đó', flush=True)
        if os.path.exists(self.ckpt): sys.exit(f'DỪNG: cả hai checkpoint trong {self.dir} đều hỏng. Không tự học lại từ đầu để khỏi tốn tiền oan.')
        return None

    def update(self, loss, clip=None):
        """Gọi sau backward(). Sai số hoặc gradient hỏng (NaN, vô cực) thì bỏ bước đó; quá 20 lần thì dừng hẳn để khỏi phí giờ GPU."""
        v = float(loss); norm = float(torch.nn.utils.clip_grad_norm_(self.params, clip or float('inf')))
        if not (math.isfinite(v) and math.isfinite(norm)):
            self.bad += 1; print(f'CẢNH BÁO: sai số = {v}, gradient = {norm} ở bước {self.step} (lần {self.bad}) -> bỏ qua bước này', flush=True)
            for o in self.opts: o.zero_grad(set_to_none=True)
            if self.bad > 20: sys.exit(f'DỪNG: số bước hỏng quá nhiều. Xoá {self.dir} rồi chạy lại với khởi đầu khác: thêm --seed 1')
            return
        for o in self.opts: o.step()
        self.losses.append(v); self.step += 1

    def end_epoch(self):
        self.epoch += 1; dt = time.time() - self.t; self.sec += dt; self.t = time.time(); n = self.cfg['epochs']
        L, self.losses = float(np.mean(self.losses)) if self.losses else float('nan'), []
        vram = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
        f = os.path.join(self.dir, 'nhat_ky.csv'); new = not os.path.exists(f)
        with open(f, 'a', newline='') as h:
            w = csv.writer(h)
            if new: w.writerow(['vong', 'buoc', 'loss', 'giay_vong', 'tong_giay', 'vram_GiB', 'buoc_hong'])
            w.writerow([self.epoch, self.step, f'{L:.6f}', f'{dt:.1f}', f'{self.sec:.0f}', f'{vram:.2f}', self.bad])
        print(f'{self.name} vòng {self.epoch}/{n} | sai số {L:.5f} | {dt:.2f} giây/vòng | còn khoảng {dt * (n - self.epoch) / 3600:.2f} giờ | bộ nhớ GPU {vram:.1f} GB', flush=True)
        if shutil.disk_usage(self.dir).free < 1 << 29: sys.exit('DỪNG: ổ đĩa còn dưới 0,5 GB. Dọn bớt rồi gõ lại đúng lệnh cũ, máy sẽ học tiếp từ vòng trước.')
        if self.epoch % 10 == 0 or self.epoch == n:
            tmp = self.ckpt + '.tmp'
            torch.save({'cfg': self.cfg, 'epoch': self.epoch, 'step': self.step, 'sec': self.sec, 'bad': self.bad, 'modules': [m.state_dict() for m in self.modules],
                        'opts': [o.state_dict() for o in self.opts], 'scheds': [s.state_dict() for s in self.scheds],
                        'rng': (random.getstate(), np.random.get_state(), torch.get_rng_state()) + ((torch.cuda.get_rng_state(),) if torch.cuda.is_available() else ())}, tmp)
            if os.path.exists(self.ckpt): os.replace(self.ckpt, self.ckpt[:-4] + '_truoc.pth')       # luôn giữ thêm bản của vòng trước
            os.replace(tmp, self.ckpt)          # ghi xong mới đổi tên: mất điện giữa chừng cũng không hỏng file
        if self.epoch % max(1, n // 5) == 0 and self.epoch < n: torch.save([m.state_dict() for m in self.modules], os.path.join(self.dir, f'moc_vong_{self.epoch:03d}.pth'))        # 4 mốc giữ lại, chỉ có trọng số
        if self.xem_thu and (self.epoch in (1, n) or self.epoch % max(1, n // 10) == 0): self._luu_anh_xem_thu()

    def _luu_anh_xem_thu(self):
        """Ghép 3 ảnh: nhiệt | thường có nhiễu | mô hình đang ra gì. Nhìn bằng mắt để biết mô hình có học hay không."""
        v, ir = add_noise(read_vi('train', XEM_THU), 25, 1)[:480, :640], read_ir('train', XEM_THU); st = [m.training for m in self.modules]
        for m in self.modules: m.eval()
        try:
            with torch.no_grad(): x = u8(self.xem_thu(v, ir)[0])
            d = os.path.join(self.dir, 'xem_thu'); os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f'vong_{self.epoch:03d}.png'), np.hstack([ir, gray(v), x[0] if len(x) == 1 else gray(x.transpose(1, 2, 0))]))
        except Exception as e: print('(không lưu được ảnh xem thử:', e, ')', flush=True)          # ảnh xem thử hỏng thì thôi, không được làm đứt buổi huấn luyện
        for m, t in zip(self.modules, st): m.train(t)
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    def finish(self, obj):
        p = os.path.join(self.dir, 'final.pth'); torch.save(obj, p + '.tmp'); os.replace(p + '.tmp', p)
        save_json(os.path.join(self.dir, 'ket_qua_train.json'), {'gio': self.sec / 3600, 'vong': self.epoch, 'vong_du_kien': self.cfg['epochs'], 'buoc': self.step, 'buoc_hong': self.bad,
                  'vram_GiB': torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'seed': self.cfg.get('seed')})
        try: ve_bieu_do(self.dir, self.name)
        except Exception as e: print('(không vẽ được biểu đồ:', e, ')')
        print(f'XONG {self.name}: {self.sec / 3600:.2f} giờ -> {os.path.relpath(p, ROOT)}', flush=True)


def worker_seed(_):
    s = torch.initial_seed() % 2 ** 32; np.random.seed(s); random.seed(s); cv2.setNumThreads(1)


def u8(t):
    return (t.clamp(0, 1) * 255).round().byte().cpu().numpy()


def ve_bieu_do(d, ten):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    with open(os.path.join(d, 'nhat_ky.csv')) as f: L = np.array([float(r['loss']) for r in csv.DictReader(f)])
    x = np.arange(1, len(L) + 1); f, a = plt.subplots(figsize=(8.4, 3.8), dpi=130)
    a.plot(x, L, color='#257de0', lw=2, solid_capstyle='round'); a.plot(x[-1], L[-1], 'o', ms=8, color='#257de0', mec='white', mew=2, clip_on=False)
    a.annotate(f'{L[-1]:.4f}'.replace('.', ','), (x[-1], L[-1]), xytext=(0, 12), textcoords='offset points', ha='right', color='#222', fontsize=11, fontweight='bold')
    a.set_title(f'Sai số huấn luyện của {ten} qua {len(L)} vòng', loc='left', fontsize=13, fontweight='bold', color='#222', pad=12); a.set_xlabel('Vòng', color='#555'); a.set_ylabel('Sai số', color='#555')
    a.set_xlim(1, max(2, len(L))); a.grid(axis='y', color='#eceff2', lw=1); a.set_axisbelow(True); a.tick_params(colors='#555', length=0)
    for k in ('top', 'right', 'left'): a.spines[k].set_visible(False)
    a.yaxis.set_major_formatter(lambda v, _: f'{v:g}'.replace('.', ',')); a.spines['bottom'].set_color('#c9cfd6'); f.tight_layout(); f.savefig(os.path.join(d, 'bieu_do.png')); plt.close(f)
