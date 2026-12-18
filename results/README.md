# Cách chấm điểm

Bảng điểm nằm ở [BANG_DIEM.md](BANG_DIEM.md). Trang này giải thích các cột và vì sao tin được.

## Chấm gì?

Đề thi gồm **907 ảnh**: 361 ảnh sạch, và 182 ảnh đêm ở ba mức nhiễu (nhẹ 15, vừa 25, nặng 50 trên thang sáng 0–255). Ảnh ghép **luôn được so với ảnh gốc sạch**: ai chép nhiễu sang là mất điểm.

**Ba câu hỏi trả lời thẳng vào đề tài** (nhóm tự đặt, đo trên ảnh đêm):

| Câu hỏi | Đo thế nào | Tốt nhất |
|---|---|---|
| Bao nhiêu **nhiễu lọt qua**? | Đưa cùng một cảnh hai lần với hạt nhiễu khác nhau. Lọc giỏi thì hai ảnh ra phải giống nhau; chỗ khác nhau chính là nhiễu lọt qua | 0% |
| **Chi tiết** còn giữ bao nhiêu? | Đưa cảnh thường và cảnh đã xoá chi tiết nhỏ, hạt nhiễu y hệt nhau. Ảnh ra đổi theo được bao nhiêu phần? | 100% |
| **Người** có nổi lên không? | Bốc một điểm trên người và một điểm ở nền cạnh đó. Bao nhiêu phần trăm số lần điểm trên người sáng hơn? Được 50% là chìm hẳn (đo trên 146 ảnh có người đủ lớn) | 100% |

**Sáu thước đo chuẩn của ngành:** VIF (mắt người còn nhận ra thông tin của ảnh nguồn không), SSIM (cấu trúc sáng tối), Qabf (đường nét còn lại), SCD (có lấy từ cả hai ảnh không), MI (lượng thông tin chung): càng cao càng tốt. Nabf (đường nét giả): càng thấp càng tốt.

## Vì sao cần thêm ba câu hỏi?

Vì thước đo chuẩn bị lừa. Chỉ cần **chép y ảnh nhiệt**, mất sạch đèn đường và biển hiệu, là đã đứng đầu VIF, MI, SSIM, Nabf ở mọi mức nhiễu. Cột "chi tiết còn giữ" lật tẩy ngay: 0%. Vì vậy không bao giờ kết luận từ một con số đứng một mình.

## Vì sao tin được?

- So với bộ chấm MATLAB mà nhiều bài báo dùng: 8 thước đo lệch không quá 0,000000005. Tự kiểm tra: `python chung/kiem_tra/kiem_tra.py`.
- Chấm lại mô hình SIBA mà bài báo công bố: lệch dưới 1% so với số in trong bài.
- Chỉ ghi "A hơn B" khi A thắng trên ít nhất 60% số ảnh **và** khác biệt không phải do may rủi (kiểm định Wilcoxon, hiệu chỉnh Holm, p < 0,05).

Bộ chấm MATLAB có hai lỗi (Nabf nhận sai thứ tự ảnh, SSIM dùng sai thang sáng), ta đã sửa. Vì vậy **cột SSIM và Nabf không so được với số in trong bài báo khác**, bốn cột còn lại thì được.

## File

| File | Là gì |
|---|---|
| `BANG_DIEM.md` | bảng để đọc |
| `anh_so_sanh.png` | một cảnh qua bốn mức nhiễu, mọi cách làm cạnh nhau |
| `<tên>/diem_tung_anh.csv`, `<tên>/phep_thu.csv` | điểm từng ảnh |
| `so_sanh_cap.csv`, `tong_hop.json` | so từng cặp mô hình; điểm trung bình và khoảng tin cậy |

Các thư mục `moc-...` và `loc-roi-SIBA` là những cách làm không cần huấn luyện thêm, dùng làm mốc.
