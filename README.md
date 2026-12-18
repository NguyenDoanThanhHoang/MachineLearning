# Hợp nhất ảnh nhiệt và ảnh thường bị nhiễu cho giám sát ban đêm

Ban đêm, camera thường thấy rõ vạch đường và biển hiệu nhưng khó thấy người. Camera nhiệt thì ngược lại. Ghép hai ảnh thành một là thấy được cả hai. Rắc rối là ảnh đêm hay bị **nhiễu**, và máy dễ nhầm hạt nhiễu với chi tiết thật.

**Câu hỏi của đồ án:** khi ảnh đêm bị nhiễu, cách xử lý nào cho ảnh ghép tốt nhất?

## Tiến độ

| Cách xử lý nhiễu | Mô hình | Vai trò | Tình trạng |
|---|---|---|---|
| Mặc kệ nhiễu, chỉ lo ghép | [SIBA](SIBA/), [RPFNet](RPFNet/) | mốc so sánh | **xong** |
| Lọc nhiễu trước, ghép sau | bộ lọc kiểu cũ + SIBA | mốc so sánh | **xong** |
| Vừa ghép vừa khử nhiễu, không cần ảnh sạch để học | Deno-IF | hướng chính | đang huấn luyện, xong sẽ thêm vào đây |
| Vừa ghép vừa khử nhiễu, có ảnh sạch để học | DSPFusion | hướng chính | học dở, xong sẽ thêm vào đây |

Còn lại: báo cáo và slide, làm khi đủ bốn mô hình. Ai làm xong việc gì thì sửa bảng này.

## Kết quả đến nay

![So sánh các cách làm trên cùng một cảnh](results/anh_so_sanh.png)

| Cách làm | Nhiễu lọt qua ↓ | Chi tiết còn giữ ↑ | Người nổi bật ↑ | VIF nhiễu nhẹ ↑ | vừa ↑ | nặng ↑ |
|---|---:|---:|---:|---:|---:|---:|
| SIBA | 97% | 92% | 81% | 0,485 | 0,310 | 0,173 |
| RPFNet | 45% | 76% | 87% | 0,532 | 0,443 | 0,320 |
| Lọc nhiễu trước, rồi SIBA | 28% | 86% | 87% | 0,867 | 0,735 | 0,442 |

Ba cột phần trăm đo ở mức nhiễu vừa. ↑ là cao thì tốt, ↓ là thấp thì tốt. Bảng đầy đủ: [results/BANG_DIEM.md](results/BANG_DIEM.md). Cách chấm: [results/README.md](results/README.md).

SIBA chép gần như nguyên nhiễu sang ảnh ghép. Chỉ cần lọc nhiễu trước bằng một bộ lọc kiểu cũ là khá hơn hẳn. Đó là cái mốc mà Deno-IF và DSPFusion phải vượt qua.

## Trong repo có gì

| | |
|---|---|
| `SIBA/` `RPFNet/` | mỗi mô hình một thư mục, có đủ: giải thích, code, nhật ký huấn luyện và trọng số |
| `chung/` | phần dùng chung: đọc ảnh, ghép ảnh, chấm điểm |
| `results/` | bảng điểm và ảnh so sánh |
| `run.py` | chạy trên máy có GPU |
| `modal_app.py` | chạy trên máy thuê ở modal.com |

Chỉ có bộ ảnh MSRS là không nằm trong repo vì nặng 0,7 GB; lệnh `chuan-bi` sẽ tự tải.

## Cách chạy

```bash
pip install -r requirements.txt       # cài PyTorch trước, đúng bản cho GPU của máy
python run.py chuan-bi                # tải bộ ảnh, tạo ảnh nhiễu, kiểm tra máy
python run.py thu SIBA                # huấn luyện thử vài bước
python run.py train SIBA              # huấn luyện thật. Bị ngắt thì gõ lại, máy học tiếp từ chỗ dừng
python run.py danh-gia SIBA           # ghép 907 ảnh thi, chấm điểm, cập nhật bảng
```

Không có GPU thì thuê máy trên modal.com, các lệnh tương tự ghi ở đầu file [modal_app.py](modal_app.py).

| Mô hình | Máy | Thời gian | Chi phí |
|---|---|---|---|
| SIBA | A10 | 22 phút | khoảng 0,5 USD |
| RPFNet | A10 | 38 phút | khoảng 0,9 USD |

Trọng số đã có sẵn nên `train` sẽ báo "đã xong". Muốn huấn luyện lại từ đầu thì xoá thư mục `log/` của mô hình trước. Máy thiếu RAM thì thêm `--workers 0`, ví dụ `python SIBA/train.py --workers 0`.

## Lưu ý khi viết báo cáo

- **Mọi trọng số trong repo đều do nhóm tự huấn luyện từ đầu**, chỉ trên MSRS (1.083 cặp để học, 361 cặp để thi). Không dùng gì học sẵn.
- Nhiễu là **nhiễu nhân tạo**; nhiễu thật của camera phức tạp hơn.
- Chỉ nói "A hơn B" khi mục 4 của [bảng điểm](results/BANG_DIEM.md) ghi như vậy.
- **SSIM và Nabf không so được với số trong bài báo khác**, lý do ở [results/README.md](results/README.md).
- Ta chỉ chấm độ sáng, không chấm màu. Mỗi mô hình mới huấn luyện một lần.
- Ảnh học và ảnh thi của MSRS chụp ở cùng khu vực (cách chia chính thức của bộ ảnh).

## Nguồn

Mạng và hàm sai số dựa trên code mà các tác giả công bố kèm bài báo. Code đó không ghi giấy phép sử dụng, nên khi viết báo cáo phải trích dẫn đủ:

- SIBA: *The Source Image is the Best Attention for Infrared and Visible Image Fusion*, ICCV 2025
- RPFNet: *Residual Prior-driven Frequency-aware Network for Image Fusion*, ACM Multimedia 2025
- Bộ ảnh MSRS: *PIAFusion*, Information Fusion 2022
