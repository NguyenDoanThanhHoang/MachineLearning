# Results: Denoise-then-Fuse (NLM → model)

Mọi metric đều tính so với ảnh gốc **sạch**. ↑ càng cao càng tốt, ↓ càng thấp càng tốt.

| Test set | Pairs | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean, day + night | 361 | 0.787 | 0.552 | 1.525 | 2.649 | 0.707 | 0.022 |  |  |  |
| Clean, night | 182 | 0.917 | 0.537 | 1.664 | 2.451 | 0.772 | 0.029 |  | 93.8% | 87.1% |
| Noisy night, σ = 15 | 182 | 0.697 | 0.425 | 1.652 | 2.227 | 0.751 | 0.037 | 32.7% | 86.9% | 87.5% |
| Noisy night, σ = 25 | 182 | 0.631 | 0.383 | 1.642 | 2.097 | 0.732 | 0.046 | 28.8% | 82.5% | 88.0% |
| Noisy night, σ = 50 | 182 | 0.532 | 0.318 | 1.617 | 1.860 | 0.693 | 0.064 | 23.5% | 71.4% | 88.8% |

## Metrics

- **VIF, Qabf, SCD, MI, SSIM, Nabf:** metric chuẩn của image fusion, công thức trong `metrics.py`. SSIM và Nabf đã sửa hai lỗi của toolkit gốc nên không so trực tiếp với số trong paper khác.
- **Noise leakage:** fuse cùng một cảnh hai lần với noise khác nhau, đo phần khác biệt còn lại ở output. 0% là khử hết noise.
- **Detail retention:** xoá chi tiết nhỏ ở input, đo output thay đổi theo bao nhiêu. 100% là giữ hết detail.
- **Person saliency:** xác suất một pixel trên người sáng hơn nền xung quanh. 50% là chìm hẳn vào nền.

Ba metric cuối do nhóm tự định nghĩa, đo trên ảnh đêm.

## Sanity check

| Check | Value | |
|---|---|---|
| Training hoàn tất (epoch) | 100/100 | pass |
| Bước train bị NaN | 0 | pass |
| Output bị NaN (ảnh) | 0 | pass |
| Pixel bị tô đen sai | 0.00% | pass |
| Có dùng ảnh visible (detail retention > 15%) | 94% | pass |
| Có dùng ảnh infrared (person saliency > 54%) | 87% | pass |

Params: 0.07M. Inference: 52 ms/image (640×480, NVIDIA A10G).
