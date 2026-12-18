# Bảng điểm

↑ là cao thì tốt, ↓ là thấp thì tốt. Ảnh ghép luôn được so với ảnh gốc sạch. Ý nghĩa từng cột ghi trong [README](../README.md).

| Phần thi | Nhiễu lọt qua ↓ | Chi tiết còn giữ ↑ | Người nổi bật ↑ | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ảnh sạch, cả ngày lẫn đêm (361 cặp) |  |  |  | 0,787 | 0,552 | 1,525 | 2,649 | 0,707 | 0,022 |
| Ảnh sạch, chỉ ban đêm (182 cặp) |  | 93,9% | 87,1% | 0,917 | 0,537 | 1,664 | 2,451 | 0,772 | 0,029 |
| Đêm, nhiễu nhẹ (σ = 15) | 51,3% | 82,0% | 86,8% | 0,532 | 0,348 | 1,612 | 1,800 | 0,652 | 0,057 |
| Đêm, nhiễu vừa (σ = 25) | 44,7% | 76,1% | 86,8% | 0,443 | 0,302 | 1,580 | 1,598 | 0,587 | 0,079 |
| Đêm, nhiễu nặng (σ = 50) | 38,8% | 64,9% | 86,5% | 0,320 | 0,235 | 1,481 | 1,250 | 0,445 | 0,128 |

## Mô hình có hỏng không?

| Kiểm tra | Số đo | |
|---|---|---|
| Học đủ số vòng | 100/100 | đạt |
| Số bước bị loạn số lúc học | 0 | đạt |
| Số ảnh ghép bị lỗi | 0 | đạt |
| Điểm ảnh bị tô đen oan | 0,00% | đạt |
| Có dùng ảnh thường không? Chi tiết còn giữ | 94% | đạt |
| Có dùng ảnh nhiệt không? Người nổi bật (riêng ảnh thường chỉ 39%) | 87% | đạt |

Mô hình có 72.074 tham số, ghép một ảnh mất 42 ms trên NVIDIA A10G.
