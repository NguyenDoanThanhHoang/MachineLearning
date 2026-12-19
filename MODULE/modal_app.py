"""Thuê máy trên modal.com cho MODULE:
  modal run modal_app.py::thu                  chạy thử 45 bước x 2 vòng, đo tốc độ & bộ nhớ thật (~1 phút)
  modal run --detach modal_app.py::train       huấn luyện thật (tự tắt sau 3,6 giờ để khoá chi phí)
  modal run modal_app.py::test                 ghép 907 ảnh thi rồi chấm điểm
  modal run modal_app.py::tai_ve               tải trọng số, nhật ký, điểm về thư mục này"""
import os, sys, subprocess
import modal

TEN = 'MODULE'; APP = '/root/app'
GPU, GIO = 'L40S', 3.6          # 48 GB VRAM, đã đo thật ~11-12.5 giây/vòng -> ~2.8-3.1 giờ (~$6.7-$7.4), tự tắt ở 3.6 giờ (~$8.6 max)
O_CHUNG = {'log': f'{TEN}/log', 'results': f'{TEN}/results'}
app = modal.App('hop-nhat-anh-dem-module')
vol = modal.Volume.from_name('hop-nhat-anh-dem', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11').apt_install('git')
         .pip_install('torch==2.6.0', index_url='https://download.pytorch.org/whl/cu124')
         .pip_install('numpy==2.3.4', 'scipy', 'opencv-python-headless<5', 'einops', 'kornia', 'info-nce-pytorch', 'matplotlib')
         .add_local_file('data.py', f'{APP}/data.py', copy=True).run_commands(f'cd {APP} && PYTHONUTF8=1 python data.py')
         .env({'TEN_MO_HINH': TEN})
         .add_local_dir('.', APP, ignore=['data/**', 'log/**', 'log_thu/**', 'results/**', '**/__pycache__/**', '*.md', '*.pdf']))
may = lambda gio=2, **k: app.function(image=image, volumes={'/vol': vol}, timeout=int(gio * 3600), **{'memory': 16384, **k})


def goi(*args):
    vol.reload()
    for noi, dich in O_CHUNG.items():
        os.makedirs(f'/vol/{dich}', exist_ok=True)
        if not os.path.islink(f'{APP}/{noi}'): os.symlink(f'/vol/{dich}', f'{APP}/{noi}')
    p = subprocess.Popen([sys.executable, '-W', 'ignore', *args], cwd=APP, env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1'})
    while True:
        try: p.wait(120); break
        except subprocess.TimeoutExpired:
            try: vol.commit()
            except Exception as e: print('(chưa đẩy được lên ổ chung, 2 phút nữa thử lại:', e, ')', flush=True)
    vol.commit()
    if p.returncode: raise RuntimeError(f'{" ".join(args)} bị hỏng, xem chữ ở trên')


@may(GIO, gpu=GPU, cpu=6)
def may_train(*them): goi('train.py', '--workers', '4', *them)


@may(gpu='L40S', cpu=6)
def may_ghep(): goi('test.py', '--chi-ghep')


@may(cpu=16)
def may_cham(): goi('test.py', '--chi-cham')


@app.local_entrypoint()
def thu(): may_train.remote('--thu', '45'); print('MODULE: chạy thử ổn.')


@app.local_entrypoint()
def train():
    v = may_train.spawn()
    if '--detach' not in sys.argv and '-d' not in sys.argv: v.get()
    else: print(f'Đã giao MODULE cho máy thuê ({GPU}), tắt máy nhà được rồi. Xem tiến độ: modal app logs {app.app_id}')
    print('Học xong thì gõ: modal run modal_app.py::test')


@app.local_entrypoint()
def test():
    may_ghep.remote(); may_cham.remote(); print('Chấm xong. Tải về: modal run modal_app.py::tai_ve')


@app.local_entrypoint()
def tai_ve():
    from concurrent.futures import ThreadPoolExecutor
    bo, viec = ('/sach/', '/nhieu15/', '/nhieu25/', '/nhieu50/', '/dang_chay', '/moc_vong_', '.tmp', '/README.md'), []
    for toi, tu in O_CHUNG.items():
        try: ds = [e.path.lstrip('/') for e in vol.iterdir('/' + tu, recursive=True) if e.type.name == 'FILE']
        except Exception: continue
        viec += [(q, toi + q[len(tu):]) for q in ds if not any(b in '/' + q for b in bo)]

    def tai(v):
        q, p = v; os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + '.tmp', 'wb') as f:
            for c in vol.read_file(q): f.write(c)
        os.replace(p + '.tmp', p)
    with ThreadPoolExecutor(12) as ex: list(ex.map(tai, viec))
    print(f'Đã tải {len(viec)} file.')
