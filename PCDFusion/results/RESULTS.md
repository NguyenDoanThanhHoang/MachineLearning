# Results: Direct (model only)

Mọi metric đều tính so với ảnh gốc **sạch**. ↑ càng cao càng tốt, ↓ càng thấp càng tốt.

| Test set | Pairs | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean, day + night | 361 | 1.051 | 0.723 | 1.696 | 4.417 | 0.698 | 0.014 |  |  |  |
| Clean, night | 182 | 1.130 | 0.704 | 1.777 | 3.317 | 0.759 | 0.014 |  | 95.7% | 86.6% |
| Noisy night, σ = 15 | 182 | 0.432 | 0.348 | 1.482 | 1.359 | 0.450 | 0.092 | 92.0% | 94.4% | 84.0% |
| Noisy night, σ = 25 | 182 | 0.297 | 0.259 | 1.249 | 0.954 | 0.275 | 0.158 | 95.3% | 91.6% | 81.3% |
| Noisy night, σ = 50 | 182 | 0.175 | 0.161 | 0.877 | 0.569 | 0.109 | 0.273 | 96.6% | 83.3% | 75.6% |

## Metrics

- **VIF, Qabf, SCD, MI, SSIM, Nabf:** metric chuẩn của image fusion, công thức trong `metrics.py`. SSIM và Nabf đã sửa hai lỗi của toolkit gốc nên không so trực tiếp với số trong paper khác.
- **Noise leakage:** fuse cùng một cảnh hai lần với noise khác nhau, đo phần khác biệt còn lại ở output. 0% là khử hết noise.
- **Detail retention:** xoá chi tiết nhỏ ở input, đo output thay đổi theo bao nhiêu. 100% là giữ hết detail.
- **Person saliency:** xác suất một pixel trên người sáng hơn nền xung quanh. 50% là chìm hẳn vào nền.

Ba metric cuối do nhóm tự định nghĩa, đo trên ảnh đêm.

## Sanity check

| Check | Value | |
|---|---|---|
| Training hoàn tất (epoch) | 200/200 | pass |
| Bước train bị NaN | 0 | pass |
| Output bị NaN (ảnh) | 0 | pass |
| Pixel bị tô đen sai | 0.07% | pass |
| Có dùng ảnh visible (detail retention > 15%) | 96% | pass |
| Có dùng ảnh infrared (person saliency > 54%) | 87% | pass |

Params: 4.60M. Inference: 375 ms/image (640×480, NVIDIA A10).
