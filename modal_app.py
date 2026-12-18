"""Chạy trên máy thuê modal.com, mỗi người dùng tài khoản của mình (pip install modal, rồi modal token new):

  modal run modal_app.py::thu --ten SIBA                    huấn luyện thử vài phút, đo tốc độ
  modal run --detach modal_app.py::train --ten SIBA         huấn luyện thật. Có --detach thì tắt máy nhà vẫn chạy. Bị ngắt thì gõ lại đúng lệnh này
  modal run modal_app.py::danh_gia --ten SIBA               ghép 907 ảnh thi rồi chấm điểm
  modal run modal_app.py::tai_ve --ten SIBA                 tải trọng số, nhật ký, điểm về repo rồi viết lại bảng điểm

Máy thuê lấy code ngay trong repo này và tự tải bộ ảnh. Kết quả nằm ở ổ chung (Volume) "hop-nhat-anh-dem" trên Modal.
"""
import os, sys, subprocess, time
import modal

APP = '/root/app'; MODELS = [m for m in ('SIBA', 'RPFNet', 'Deno-IF', 'DSPFusion') if os.path.isdir(m) or os.path.isdir(f'{APP}/{m}')]
app = modal.App('hop-nhat-anh-dem'); vol = modal.Volume.from_name('hop-nhat-anh-dem', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11').apt_install('git')
         .pip_install('torch==2.6.0', index_url='https://download.pytorch.org/whl/cu124')
         .pip_install('numpy==2.3.4', 'scipy', 'opencv-python-headless<5', 'einops', 'kornia', 'info-nce-pytorch', 'matplotlib', 'Pillow'))
for f in ('chuan_bi.py', 'common.py', 'ma_kiem_tra.json'): image = image.add_local_file(f'chung/{f}', f'{APP}/chung/{f}', copy=True)
image = image.run_commands(f'cd {APP} && PYTHONUTF8=1 python chung/chuan_bi.py').add_local_dir('chung', f'{APP}/chung', ignore=['**/__pycache__/**', 'kiem_tra/**'])
for m in MODELS: image = image.add_local_dir(m, f'{APP}/{m}', ignore=['**/__pycache__/**', 'log/**', 'log_thu/**', '*.pdf', '*.md'])
may = lambda gio=2, **k: app.function(image=image, volumes={'/vol': vol}, timeout=int(gio * 3600), **{'cpu': 8, 'memory': 16384, **k})      # quá giờ là máy tự tắt để khỏi tốn tiền


def goi(*args):
    """Chạy một file Python trong repo. Cứ 2 phút đẩy kết quả lên ổ chung một lần: máy tắt đột ngột cũng chỉ mất vài phút."""
    vol.reload()
    for noi, dich in [(f'{m}/log', f'/vol/runs/{m}') for m in MODELS] + [('results', '/vol/results/tu-train')]:
        os.makedirs(dich, exist_ok=True)
        if not os.path.islink(f'{APP}/{noi}'): os.symlink(dich, f'{APP}/{noi}')
    p = subprocess.Popen([sys.executable, '-W', 'ignore', *args], cwd=APP, env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1'})
    while True:
        try: p.wait(120); break
        except subprocess.TimeoutExpired:
            try: vol.commit()
            except Exception as e: print('(chưa đẩy được lên ổ chung, 2 phút nữa thử lại:', e, ')', flush=True)
    vol.commit()
    if p.returncode: raise RuntimeError(f'{" ".join(args)} bị hỏng, xem chữ ở trên')


# ------------------------------------------------------------------ huấn luyện
@may(gpu='A10')
def train_nho(m, *them): goi(f'{m}/train.py', '--workers', '8', *them)


@may(gio=10, gpu='H100')
def train_to(m, *them): goi(f'{m}/train.py', '--workers', '8', *them)


@app.local_entrypoint()
def thu(ten: str):
    (train_nho if ten in ('SIBA', 'RPFNet') else train_to).remote(ten, '--thu', '50'); print(f'{ten}: chạy thử ổn. Huấn luyện thật: modal run --detach modal_app.py::train --ten {ten}')


@app.local_entrypoint()
def train(ten: str):
    v = (train_nho if ten in ('SIBA', 'RPFNet') else train_to).spawn(ten)          # giao việc rồi buông ra: máy nhà tắt hay mất mạng cũng không ảnh hưởng
    if '--detach' not in sys.argv and '-d' not in sys.argv: v.get()        # quên --detach thì phải ngồi chờ, vì thoát ra là máy thuê dừng
    else: print(f'Đã giao cho máy thuê, tắt máy nhà được rồi. Xem tiến độ: modal app logs {app.app_id}')
    print(f'Học xong thì gõ: modal run modal_app.py::danh_gia --ten {ten}')


# ------------------------------------------------------------------ ghép ảnh thi, chấm điểm, tải về
@may(gpu='A10', cpu=4)
def ghep(m): goi('chung/ghep_anh.py', m)


@may(cpu=4)
def ghep_cpu(m): goi('chung/ghep_anh.py', m)


@may(cpu=16)
def cham(): goi('chung/cham_diem.py')


@app.local_entrypoint()
def danh_gia(ten: str):
    """Nhiều tên thì cách nhau bằng dấu phẩy. Ngoài 4 mô hình còn có loc-roi-SIBA và các mốc moc-..., xem trong chung/ghep_anh.py."""
    for v in [(ghep_cpu if m.startswith('moc-') else ghep).spawn(m) for m in ten.split(',')]: v.get()
    cham.remote(); print(f'XONG. Tiếp theo: modal run modal_app.py::tai_ve --ten {ten}')


@app.local_entrypoint()
def tai_ve(ten: str):
    """Bỏ qua hàng nghìn ảnh ghép lẻ và checkpoint. Bảng điểm viết lại ngay tại máy, để gộp cả phần người khác đã làm."""
    bo, so = ('/sach/', '/nhieu15/', '/nhieu25/', '/nhieu50/', '/dang_chay', '/moc_vong_', '.tmp', '.md'), 0
    for m in ten.split(','):
        for tu, toi in ((f'runs/{m}/', f'{m}/log/'), (f'results/tu-train/{m}/', f'results/{m}/')):
            try: ds = [e.path.lstrip('/') for e in vol.iterdir('/' + tu, recursive=True) if e.type.name == 'FILE']
            except Exception: continue          # chưa có thư mục này
            for q in ds:
                if any(b in '/' + q for b in bo): continue
                p = toi + q[len(tu):]; os.makedirs(os.path.dirname(p), exist_ok=True); so += 1
                with open(p + '.tmp', 'wb') as f:
                    for c in vol.read_file(q): f.write(c)
                os.replace(p + '.tmp', p)
    print('Đã tải', so, 'file.')
    if subprocess.call([sys.executable, 'run.py', 'bang-diem']): print('Chưa viết lại được bảng điểm. Gõ: python run.py bang-diem')
