# Results: Direct (model only)

Mọi metric đều tính so với ảnh gốc **sạch**. ↑ càng cao càng tốt, ↓ càng thấp càng tốt.

| Test set | Pairs | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean, day + night | 361 | 1.077 | 0.716 | 1.685 | 5.627 | 0.707 | 0.011 |  |  |  |
| Clean, night | 182 | 1.154 | 0.698 | 1.770 | 4.505 | 0.770 | 0.011 |  | 96.5% | 86.9% |
| Noisy night, σ = 15 | 182 | 0.485 | 0.362 | 1.481 | 1.605 | 0.460 | 0.088 | 90.7% | 94.9% | 84.1% |
| Noisy night, σ = 25 | 182 | 0.310 | 0.259 | 1.243 | 1.011 | 0.268 | 0.158 | 97.1% | 92.3% | 81.0% |
| Noisy night, σ = 50 | 182 | 0.173 | 0.154 | 0.852 | 0.572 | 0.101 | 0.278 | 99.6% | 84.3% | 73.2% |

## Metrics

- **VIF, Qabf, SCD, MI, SSIM, Nabf:** metric chuẩn của image fusion, công thức trong `metrics.py`. SSIM và Nabf đã sửa hai lỗi của toolkit gốc nên không so trực tiếp với số trong paper khác.
- **Noise leakage:** fuse cùng một cảnh hai lần với noise khác nhau, đo phần khác biệt còn lại ở output. 0% là khử hết noise.
- **Detail retention:** xoá chi tiết nhỏ ở input, đo output thay đổi theo bao nhiêu. 100% là giữ hết detail.
- **Person saliency:** xác suất một pixel trên người sáng hơn nền xung quanh. 50% là chìm hẳn vào nền.

Ba metric cuối do nhóm tự định nghĩa, đo trên ảnh đêm.

## Sanity check

| Check | Value | |
|---|---|---|
| Training hoàn tất (epoch) | 60/60 | pass |
| Bước train bị NaN | 0 | pass |
| Output bị NaN (ảnh) | 0 | pass |
| Pixel bị tô đen sai | 0.00% | pass |
| Có dùng ảnh visible (detail retention > 15%) | 97% | pass |
| Có dùng ảnh infrared (person saliency > 54%) | 87% | pass |

Params: 0.57M. Inference: 103 ms/image (640×480, NVIDIA A10).
