# Bảng điểm

Mũi tên ↑ là cao thì tốt, ↓ là thấp thì tốt. **Chữ đậm** là tốt nhất, không tính hai dòng "chép y", vốn là bài hỏng cố ý để thử thước đo. Cách chấm: [README.md](README.md).

## 1. Tóm tắt

Ba cột phần trăm đo ở mức nhiễu vừa.

| Cách làm | Nhiễu lọt qua ↓ | Chi tiết còn giữ ↑ | Người nổi bật ↑ | VIF nhiễu nhẹ ↑ | vừa ↑ | nặng ↑ |
|---|---:|---:|---:|---:|---:|---:|
| SIBA | 97,1% | **92,3%** | 81,0% | 0,485 | 0,310 | 0,173 |
| RPFNet | 44,7% | 76,1% | 86,8% | 0,532 | 0,443 | 0,320 |
| Lọc nhiễu trước, rồi SIBA | 28,3% | 85,8% | 86,7% | **0,867** | **0,735** | **0,442** |
| Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI) | **27,9%** | 81,1% | **87,0%** | 0,758 | 0,617 | 0,382 |

## 2. Ba phép thử trả lời câu hỏi của đồ án (ảnh đêm)

**Ảnh sạch, chỉ ban đêm (182 cặp)**

| Cách làm | Chi tiết còn giữ ↑ | Người nổi bật ↑ |
|---|---:|---:|
| SIBA | **96,5%** | 86,9% |
| RPFNet | 93,9% | 87,1% |
| Lọc nhiễu trước, rồi SIBA | **96,5%** | 86,9% |
| Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI) | 90,3% | **87,2%** |
| Lấy ảnh sáng hơn, không lọc (không AI) | 90,3% | **87,2%** |
| Chép y ảnh thường | 100,0% | 39,1% |
| Chép y ảnh nhiệt | 0,0% | 94,5% |

**Nhiễu nhẹ, σ = 15 (182 cặp)**

| Cách làm | Nhiễu lọt qua ↓ | Chi tiết còn giữ ↑ | Người nổi bật ↑ |
|---|---:|---:|---:|
| SIBA | 90,7% | **94,9%** | 84,1% |
| RPFNet | 51,3% | 82,0% | 86,8% |
| Lọc nhiễu trước, rồi SIBA | 29,5% | 90,1% | 87,0% |
| Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI) | **29,0%** | 84,6% | **87,2%** |
| Lấy ảnh sáng hơn, không lọc (không AI) | 76,7% | 87,8% | 86,6% |
| Chép y ảnh thường | 100,0% | 96,5% | 42,4% |
| Chép y ảnh nhiệt | 0,0% | 0,0% | 94,5% |

**Nhiễu vừa, σ = 25 (182 cặp)**

| Cách làm | Nhiễu lọt qua ↓ | Chi tiết còn giữ ↑ | Người nổi bật ↑ |
|---|---:|---:|---:|
| SIBA | 97,1% | **92,3%** | 81,0% |
| RPFNet | 44,7% | 76,1% | 86,8% |
| Lọc nhiễu trước, rồi SIBA | 28,3% | 85,8% | 86,7% |
| Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI) | **27,9%** | 81,1% | **87,0%** |
| Lấy ảnh sáng hơn, không lọc (không AI) | 80,9% | 85,4% | 85,6% |
| Chép y ảnh thường | 100,0% | 93,4% | 44,1% |
| Chép y ảnh nhiệt | 0,0% | 0,0% | 94,5% |

**Nhiễu nặng, σ = 50 (182 cặp)**

| Cách làm | Nhiễu lọt qua ↓ | Chi tiết còn giữ ↑ | Người nổi bật ↑ |
|---|---:|---:|---:|
| SIBA | 99,6% | **84,3%** | 73,2% |
| RPFNet | 38,8% | 64,9% | **86,5%** |
| Lọc nhiễu trước, rồi SIBA | 25,8% | 73,2% | 84,8% |
| Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI) | **25,6%** | 70,2% | 85,4% |
| Lấy ảnh sáng hơn, không lọc (không AI) | 87,2% | 78,4% | 81,9% |
| Chép y ảnh thường | 100,0% | 85,0% | 45,9% |
| Chép y ảnh nhiệt | 0,0% | 0,0% | 94,5% |

## 3. Sáu thước đo chuẩn

**Ảnh sạch (361 cặp)**

| Cách làm | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SIBA | **1,077** | **0,716** | **1,685** | 5,627 | 0,707 | 0,011 |
| RPFNet | 0,787 | 0,552 | 1,525 | 2,649 | 0,707 | 0,022 |
| Lọc nhiễu trước, rồi SIBA | 1,076 | **0,716** | 1,684 | 5,619 | 0,707 | 0,011 |
| Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI) | 1,040 | 0,712 | 1,630 | 6,531 | **0,709** | **0,000** |
| Lấy ảnh sáng hơn, không lọc (không AI) | 1,041 | 0,713 | 1,630 | **6,541** | **0,709** | **0,000** |
| Chép y ảnh thường | 1,044 | 0,647 | 0,900 | 6,882 | 0,706 | 0,000 |
| Chép y ảnh nhiệt | 1,029 | 0,387 | 0,352 | 5,692 | 0,706 | 0,000 |

**Nhiễu nhẹ, σ = 15 (182 cặp)**

| Cách làm | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SIBA | 0,485 | 0,362 | 1,481 | 1,605 | 0,460 | 0,088 |
| RPFNet | 0,532 | 0,348 | 1,612 | 1,800 | 0,652 | 0,057 |
| Lọc nhiễu trước, rồi SIBA | **0,867** | **0,544** | **1,719** | 3,401 | **0,746** | 0,020 |
| Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI) | 0,758 | 0,498 | 1,667 | **3,676** | 0,743 | **0,014** |
| Lấy ảnh sáng hơn, không lọc (không AI) | 0,550 | 0,411 | 1,549 | 2,971 | 0,534 | 0,062 |
| Chép y ảnh thường | 0,354 | 0,265 | 0,819 | 1,307 | 0,402 | 0,100 |
| Chép y ảnh nhiệt | 1,037 | 0,475 | 0,366 | 5,384 | 0,768 | 0,000 |

**Nhiễu vừa, σ = 25 (182 cặp)**

| Cách làm | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SIBA | 0,310 | 0,259 | 1,243 | 1,011 | 0,268 | 0,158 |
| RPFNet | 0,443 | 0,302 | 1,580 | 1,598 | 0,587 | 0,079 |
| Lọc nhiễu trước, rồi SIBA | **0,735** | **0,478** | **1,653** | 2,929 | **0,710** | 0,029 |
| Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI) | 0,617 | 0,428 | 1,595 | **3,164** | 0,700 | **0,023** |
| Lấy ảnh sáng hơn, không lọc (không AI) | 0,386 | 0,318 | 1,378 | 2,522 | 0,366 | 0,115 |
| Chép y ảnh thường | 0,259 | 0,207 | 0,767 | 0,904 | 0,247 | 0,165 |
| Chép y ảnh nhiệt | 1,037 | 0,475 | 0,366 | 5,384 | 0,768 | 0,000 |

**Nhiễu nặng, σ = 50 (182 cặp)**

| Cách làm | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SIBA | 0,173 | 0,154 | 0,852 | 0,572 | 0,101 | 0,278 |
| RPFNet | 0,320 | 0,235 | **1,481** | 1,250 | 0,445 | 0,128 |
| Lọc nhiễu trước, rồi SIBA | **0,442** | **0,336** | 1,436 | 1,906 | **0,574** | 0,051 |
| Lọc nhiễu, rồi lấy ảnh sáng hơn (không AI) | 0,382 | 0,303 | 1,381 | **2,176** | 0,563 | **0,046** |
| Lấy ảnh sáng hơn, không lọc (không AI) | 0,216 | 0,194 | 1,003 | 1,932 | 0,147 | 0,230 |
| Chép y ảnh thường | 0,158 | 0,132 | 0,614 | 0,528 | 0,098 | 0,280 |
| Chép y ảnh nhiệt | 1,037 | 0,475 | 0,366 | 5,384 | 0,768 | 0,000 |

## 4. Ai hơn ai, có chắc không? (nhiễu vừa)

Chỉ ghi "hơn" khi thắng trên ít nhất 60% số ảnh và khác biệt không phải do may rủi (Wilcoxon, hiệu chỉnh Holm, p < 0,05). Trong ngoặc là tỷ lệ ảnh thắng. Đủ mọi mức nhiễu và thước đo: so_sanh_cap.csv.

| So | Nhiễu lọt qua | Chi tiết còn giữ | Người nổi bật | VIF |
|---|---|---|---|---|
| SIBA – RPFNet | RPFNet hơn (100%) | SIBA hơn (99%) | RPFNet hơn (95%) | RPFNet hơn (97%) |
| SIBA – Lọc nhiễu trước, rồi SIBA | Lọc nhiễu trước, rồi SIBA hơn (100%) | SIBA hơn (100%) | Lọc nhiễu trước, rồi SIBA hơn (98%) | Lọc nhiễu trước, rồi SIBA hơn (100%) |
| RPFNet – Lọc nhiễu trước, rồi SIBA | Lọc nhiễu trước, rồi SIBA hơn (100%) | Lọc nhiễu trước, rồi SIBA hơn (95%) | ngang nhau | Lọc nhiễu trước, rồi SIBA hơn (98%) |

## 5. Mô hình có hỏng không?

Ô in đậm là trượt. Khi đó: xoá thư mục `log/` của mô hình rồi huấn luyện lại với khởi đầu khác, ví dụ `python SIBA/train.py --seed 1`.

| | SIBA | RPFNet |
|---|---|---|
| Học đủ số vòng | 60/60 | 100/100 |
| Số bước bị loạn số | 0 | 0 |
| Sai số, từ 10% vòng đầu tới 10% vòng cuối | 0,051 → 0,030 | 1,195 → 1,066 |
| Số ảnh bị lỗi | 0 | 0 |
| Điểm ảnh bị tô đen oan | 0,00% | 0,00% |
| Có dùng ảnh thường không? Chi tiết còn giữ | 97% | 94% |
| Có dùng ảnh nhiệt không? Người nổi bật (riêng ảnh thường chỉ 39%) | 87% | 87% |
| VIF / Qabf / SCD trên ảnh sạch | 1,077 / 0,716 / 1,685 | 0,787 / 0,552 / 1,525 |
| Như trên, với trọng số bài báo công bố | 1,064 / 0,718 / 1,708 | 0,793 / 0,447 / 1,482 |
| Số tham số | 565.941 | 72.074 |
| Thời gian ghép một ảnh | 103 ms (NVIDIA A10) | 42 ms (NVIDIA A10G) |
| **Kết luận** | **đạt** | **đạt** |

Chưa huấn luyện: Deno-IF, DSPFusion.
