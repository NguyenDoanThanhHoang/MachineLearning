# SIBA

Lấy chính ảnh nhiệt làm bản đồ chỉ chỗ cần nhìn kỹ trong ảnh thường, rồi làm ngược lại. Mô hình nhỏ, chỉ biết ghép, không biết khử nhiễu.

- **Vai trò:** mốc so sánh, kiểu "giữ lại mọi thứ".
- **Tình trạng:** đã huấn luyện xong, 60/60 vòng, 22 phút trên GPU A10.
- **Bài báo:** The Source Image is the Best Attention for Infrared and Visible Image Fusion, ICCV 2025 ([đọc bài](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_The_Source_Image_is_the_Best_Attention_for_Infrared_and_ICCV_2025_paper.pdf)).

## Kết quả

| Trên 361 ảnh sạch | VIF | Qabf | SCD |
|---|---:|---:|---:|
| Ta huấn luyện | 1,077 | 0,716 | 1,685 |
| Trọng số bài báo công bố, ta tự chấm | 1,064 | 0,718 | 1,708 |
| Số in trong bài báo | 1,061 | 0,715 | 1,700 |

Ba dòng gần như trùng nhau: huấn luyện lại đúng, và bộ chấm điểm của ta cũng đúng.

Khi ảnh bị nhiễu thì SIBA chép gần như nguyên nhiễu sang: ở mức nhiễu vừa, 97% nhiễu lọt qua.

## Nhật ký huấn luyện

![Biểu đồ sai số](log/bieu_do.png)

Sai số giảm từ 0,0933 xuống 0,0291 rồi chững lại (mấy vòng cuối chỉ đổi 0,4%), không có bước nào bị lỗi. Dưới đây là vòng 1 và vòng 60; mỗi tấm gồm ảnh nhiệt, ảnh thường bị nhiễu, và ảnh mô hình ghép ra:

![Vòng 1](log/xem_thu/vong_001.png)
![Vòng 60](log/xem_thu/vong_060.png)

## Cách huấn luyện

Đúng như bài báo: 60 vòng, mỗi lô 4 mảnh 128 x 128, tốc độ học 1e-4, giảm một nửa sau mỗi 25 vòng. Khác một chỗ: chỉ học trên MSRS, không thêm 200 cặp ảnh RoadScene, vì cả bốn mô hình phải học chung một bộ ảnh.

| File | Là gì |
|---|---|
| `model.py`, `loss.py`, `train.py` | mạng, sai số, huấn luyện |
| `log/final.pth` | trọng số sau khi học xong |
| `log/nhat_ky.csv` | số liệu từng vòng |
