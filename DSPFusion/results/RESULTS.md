# Results

Mọi metric đều tính so với ảnh gốc **sạch**. ↑ càng cao càng tốt, ↓ càng thấp càng tốt.

| Test set | Pairs | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean, day + night | 361 | 1.059 | 0.711 | 1.652 | 5.065 | 0.714 | 0.009 |  |  |  |
| Clean, night | 182 | 1.125 | 0.687 | 1.756 | 3.857 | 0.781 | 0.008 |  | 94.9% | 87.2% |
| Noisy night, σ = 15 | 182 | 0.962 | 0.600 | 1.749 | 3.012 | 0.776 | 0.011 | 12.3% | 84.6% | 87.5% |
| Noisy night, σ = 25 | 182 | 0.938 | 0.584 | 1.740 | 2.935 | 0.774 | 0.013 | 10.5% | 81.1% | 87.7% |
| Noisy night, σ = 50 | 182 | 0.898 | 0.549 | 1.719 | 2.773 | 0.769 | 0.015 | 8.8% | 73.1% | 88.0% |

## Metrics

- **VIF, Qabf, SCD, MI, SSIM, Nabf:** metric chuẩn của image fusion, công thức trong `metrics.py`. SSIM và Nabf đã sửa hai lỗi của toolkit gốc nên không so trực tiếp với số trong paper khác.
- **Noise leakage:** fuse cùng một cảnh hai lần với noise khác nhau, đo phần khác biệt còn lại ở output. 0% là khử hết noise.
- **Detail retention:** xoá chi tiết nhỏ ở input, đo output thay đổi theo bao nhiêu. 100% là giữ hết detail.
- **Person saliency:** xác suất một pixel trên người sáng hơn nền xung quanh. 50% là chìm hẳn vào nền.

Ba metric cuối do nhóm tự định nghĩa, đo trên ảnh đêm.

## Sanity check

| Check | Value | |
|---|---|---|
| Training hoàn tất (epoch) | 25/25 và 25/25 | pass |
| Bước train bị NaN | 0 và 0 | pass |
| Output bị NaN (ảnh) | 0 | pass |
| Pixel bị tô đen sai | 0.00% | pass |
| Có dùng ảnh visible (detail retention > 15%) | 95% | pass |
| Có dùng ảnh infrared (person saliency > 54%) | 87% | pass |

Params: 14.01M. Inference: 268 ms/image (640×480, NVIDIA A10).
