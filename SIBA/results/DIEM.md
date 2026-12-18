# Bảng điểm

↑ là cao thì tốt, ↓ là thấp thì tốt. Ảnh ghép luôn được so với ảnh gốc sạch. Ý nghĩa từng cột ghi trong [README](../README.md).

| Phần thi | Nhiễu lọt qua ↓ | Chi tiết còn giữ ↑ | Người nổi bật ↑ | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ảnh sạch, cả ngày lẫn đêm (361 cặp) |  |  |  | 1,077 | 0,716 | 1,685 | 5,627 | 0,707 | 0,011 |
| Ảnh sạch, chỉ ban đêm (182 cặp) |  | 96,5% | 86,9% | 1,154 | 0,698 | 1,770 | 4,505 | 0,770 | 0,011 |
| Đêm, nhiễu nhẹ (σ = 15) | 90,7% | 94,9% | 84,1% | 0,485 | 0,362 | 1,481 | 1,605 | 0,460 | 0,088 |
| Đêm, nhiễu vừa (σ = 25) | 97,1% | 92,3% | 81,0% | 0,310 | 0,259 | 1,243 | 1,011 | 0,268 | 0,158 |
| Đêm, nhiễu nặng (σ = 50) | 99,6% | 84,3% | 73,2% | 0,173 | 0,154 | 0,852 | 0,572 | 0,101 | 0,278 |

## Mô hình có hỏng không?

| Kiểm tra | Số đo | |
|---|---|---|
| Học đủ số vòng | 60/60 | đạt |
| Số bước bị loạn số lúc học | 0 | đạt |
| Số ảnh ghép bị lỗi | 0 | đạt |
| Điểm ảnh bị tô đen oan | 0,00% | đạt |
| Có dùng ảnh thường không? Chi tiết còn giữ | 97% | đạt |
| Có dùng ảnh nhiệt không? Người nổi bật (riêng ảnh thường chỉ 39%) | 87% | đạt |

Mô hình có 565.941 tham số, ghép một ảnh mất 103 ms trên NVIDIA A10.
