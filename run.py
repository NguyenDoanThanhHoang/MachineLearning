"""Năm lệnh, gõ ở thư mục gốc:

  python run.py chuan-bi             tải bộ ảnh, tạo ảnh nhiễu, xem máy có đủ điều kiện không
  python run.py thu SIBA             huấn luyện thử vài bước, xem có chạy được không
  python run.py train SIBA           huấn luyện thật. Bị ngắt thì gõ lại đúng lệnh này, máy học tiếp từ chỗ dừng
  python run.py danh-gia SIBA        ghép 907 ảnh thi rồi chấm điểm
  python run.py bang-diem            viết lại bảng điểm và biểu đồ từ số đã có, không cần GPU

Tên mô hình là tên thư mục: SIBA, RPFNet. Bỏ trống tên là làm tất cả.
"""
import os, sys, time, shutil, subprocess
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ROOT, 'chung'))


def goi(*args):
    """Chạy một file Python. Trả về True nếu ổn."""
    return subprocess.call([sys.executable, '-W', 'ignore', *args], cwd=ROOT, env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1'}) == 0


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); return True
    if sys.argv[1] == 'chuan-bi': return goi('chung/chuan_bi.py')
    from common import MODELS, HAI_BUOC, MOC, TRONG_SO
    viec, chon = sys.argv[1], sys.argv[2:]; la = [x for x in chon if x not in MODELS + HAI_BUOC + MOC]
    if viec not in ('thu', 'train', 'danh-gia', 'bang-diem') or la: print('Không hiểu:', ' '.join(la or [viec]), '\n\n' + __doc__); return False
    ok = {}
    if viec == 'thu':
        for m in chon or MODELS: ok[m] = goi(f'{m}/train.py', '--thu', '10'); shutil.rmtree(os.path.join(ROOT, m, 'log_thu'), ignore_errors=True)
        print('\nCHẠY THỬ: ' + ', '.join(f'{m} {"ổn" if x else "HỎNG"}' for m, x in ok.items())); return all(ok.values())
    if viec == 'train':
        for m in chon or MODELS:
            for _ in range(3):            # bị ngắt thì tự học tiếp, tối đa 3 lần
                if goi(f'{m}/train.py'): break
                time.sleep(20)
            ok[m] = os.path.exists(TRONG_SO[m])
        goi('chung/bieu_do.py'); print('\nHUẤN LUYỆN: ' + ', '.join(f'{m} {"xong" if x else "CHƯA XONG"}' for m, x in ok.items())); return all(ok.values())
    if viec == 'danh-gia':
        for m in chon or MODELS + HAI_BUOC + MOC: goi('chung/ghep_anh.py', m)
    return goi('chung/cham_diem.py') and goi('chung/bieu_do.py')


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
