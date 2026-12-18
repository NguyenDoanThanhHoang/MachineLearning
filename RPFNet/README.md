# RPFNet

Lấy ảnh này trừ ảnh kia để biết mỗi ảnh có gì riêng, rồi giữ lại những thứ riêng đó. Mô hình siêu nhẹ (0,07 triệu tham số), chỉ biết ghép, không được dạy khử nhiễu.

- **Vai trò:** mốc so sánh, kiểu siêu nhẹ.
- **Tình trạng:** đã huấn luyện xong, 100/100 vòng, 38 phút trên GPU A10.
- **Bài báo:** Residual Prior-driven Frequency-aware Network for Image Fusion, ACM Multimedia 2025 ([đọc bài](https://arxiv.org/pdf/2507.06735)).

## Kết quả

| Trên 361 ảnh sạch | VIF | Qabf | SCD |
|---|---:|---:|---:|
| Ta huấn luyện | 0,787 | 0,552 | 1,525 |
| Trọng số bài báo công bố, ta tự chấm | 0,793 | 0,447 | 1,482 |

Bản ta huấn luyện ngang hoặc nhỉnh hơn. Khi ảnh bị nhiễu vừa: 45% nhiễu lọt qua, giữ được 76% chi tiết.

Bảng điểm đầy đủ: [results/DIEM.md](results/DIEM.md). Ảnh ghép một cảnh đêm khi sạch và khi nhiễu vừa:

![Ảnh sạch](results/mau/sach_00882N.png)
![Nhiễu vừa](results/mau/nhieu25_00882N.png)

## Nhật ký huấn luyện

![Biểu đồ sai số](log/bieu_do.png)

Sai số giảm từ 1,5673 xuống 1,0656 rồi chững lại (mấy vòng cuối chỉ đổi 0,1%), không có bước nào bị lỗi. Dưới đây là vòng 1 và vòng 100; mỗi tấm gồm ảnh nhiệt, ảnh thường bị nhiễu, và ảnh mô hình ghép ra:

![Vòng 1](log/xem_thu/vong_001.png)
![Vòng 100](log/xem_thu/vong_100.png)

## Cách huấn luyện

Đúng như bài báo: 100 vòng, mỗi lô 16 trong 3.383 mảnh 128 x 128, tốc độ học 1e-3, giảm một nửa ở vòng 20, 40, 60, 80. Khác một chỗ: mảnh cắt từ MSRS thay vì bộ FLIR, để mọi mô hình trong đồ án học chung một bộ ảnh.

**Cái bẫy cần nhớ:** khi chạy mô hình này **không được gọi `eval()`**. Bài báo cho mạng tự chuẩn hoá theo chính bức ảnh đang xử lý; gọi `eval()` là điểm tụt hẳn (thử trọng số bài báo trên 31 ảnh: VIF từ 0,81 xuống 0,53).

## Cách chạy

Đứng trong thư mục này mà gõ. Thư mục đã có đủ code, trọng số và điểm; chỉ bộ ảnh MSRS (0,7 GB) là phải tải thêm bằng lệnh `data.py`.

```bash
pip install -r requirements.txt     # cài PyTorch trước, đúng bản cho GPU của máy
python data.py                      # tải bộ ảnh, tạo ảnh nhiễu, xem máy có đủ điều kiện không
python test.py --thu 5              # ghép thử 5 ảnh mỗi phần thi
python test.py                      # ghép đủ 907 ảnh rồi chấm điểm
python train.py                     # huấn luyện. Bị ngắt thì gõ lại, máy học tiếp từ chỗ dừng
```

Trọng số đã có sẵn nên `train.py` sẽ báo "đã huấn luyện xong". Muốn huấn luyện lại từ đầu thì đổi tên thư mục `log/` trước. Không có GPU thì xem đầu file `modal_app.py` để thuê máy.

## Các cột điểm nghĩa là gì?

Bài thi có 361 cặp ảnh sạch và 182 cặp ảnh đêm ở ba mức nhiễu. Ảnh ghép **luôn được so với ảnh gốc sạch**: chép nhiễu sang là mất điểm.

| Cột | Hỏi điều gì |
|---|---|
| Nhiễu lọt qua ↓ | Đưa cùng một cảnh hai lần với hạt nhiễu khác nhau; hai ảnh ra khác nhau bao nhiêu thì nhiễu lọt qua bấy nhiêu |
| Chi tiết còn giữ ↑ | Xoá chi tiết nhỏ khỏi ảnh vào thì ảnh ra đổi theo được bao nhiêu phần |
| Người nổi bật ↑ | Bao nhiêu phần trăm số lần điểm trên người sáng hơn nền ngay cạnh; 50% là chìm hẳn |
| VIF, SSIM, Qabf, SCD, MI ↑ | Thước đo chuẩn của ngành: giữ được bao nhiêu thông tin, cấu trúc, đường nét của hai ảnh nguồn |
| Nabf ↓ | Đường nét giả, không có thật |

Ba cột đầu do nhóm tự đặt. Cột SSIM và Nabf không so được với số trong bài báo khác, vì ta đã sửa hai lỗi của bộ chấm gốc (ghi ở đầu `metrics.py`).

## Trong thư mục có gì

| File | Là gì |
|---|---|
| `model.py`, `loss.py` | mạng và sai số |
| `train.py`, `trainer.py` | huấn luyện |
| `test.py`, `metrics.py` | ghép ảnh thi và chấm điểm |
| `data.py` | tải và đọc bộ ảnh |
| `modal_app.py` | chạy trên máy thuê modal.com |
| `log/` | nhật ký huấn luyện; `final.pth` là trọng số, `nhat_ky.csv` là số liệu từng vòng |
| `results/` | bảng điểm `DIEM.md`, điểm từng ảnh, ảnh mẫu |

## Lưu ý khi viết báo cáo

- Trọng số do nhóm tự huấn luyện từ đầu, chỉ trên MSRS (1.083 cặp để học, 361 cặp để thi), không dùng gì học sẵn. Mới huấn luyện một lần.
- Nhiễu là nhiễu nhân tạo, và ta chỉ chấm độ sáng, không chấm màu.
- Mạng và sai số dựa trên code mà tác giả công bố kèm bài báo, nên báo cáo phải trích dẫn bài báo ở đầu trang.
