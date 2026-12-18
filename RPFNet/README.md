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

## Nhật ký huấn luyện

![Biểu đồ sai số](log/bieu_do.png)

Sai số giảm từ 1,5673 xuống 1,0656 rồi chững lại (mấy vòng cuối chỉ đổi 0,1%), không có bước nào bị lỗi. Dưới đây là vòng 1 và vòng 100; mỗi tấm gồm ảnh nhiệt, ảnh thường bị nhiễu, và ảnh mô hình ghép ra:

![Vòng 1](log/xem_thu/vong_001.png)
![Vòng 100](log/xem_thu/vong_100.png)

## Cách huấn luyện

Đúng như bài báo: 100 vòng, mỗi lô 16 trong 3.383 mảnh 128 x 128, tốc độ học 1e-3, giảm một nửa ở vòng 20, 40, 60, 80. Khác một chỗ: mảnh cắt từ MSRS thay vì bộ FLIR, vì cả bốn mô hình phải học chung một bộ ảnh.

**Cái bẫy cần nhớ:** khi chạy mô hình này **không được gọi `eval()`**. Bài báo cho mạng tự chuẩn hoá theo chính bức ảnh đang xử lý; gọi `eval()` là điểm tụt hẳn (thử trọng số bài báo trên 31 ảnh: VIF từ 0,81 xuống 0,53).

| File | Là gì |
|---|---|
| `model.py`, `loss.py`, `train.py` | mạng, sai số, huấn luyện |
| `log/final.pth` | trọng số sau khi học xong |
| `log/nhat_ky.csv` | số liệu từng vòng |
