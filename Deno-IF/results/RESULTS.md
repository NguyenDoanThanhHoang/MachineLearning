# Results

Mọi metric đều tính so với ảnh gốc **sạch**. ↑ càng cao càng tốt, ↓ càng thấp càng tốt.

| Test set | Pairs | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean, day + night | 361 | 0.810 | 0.556 | 1.833 | 2.906 | 0.714 | 0.006 |  |  |  |
| Clean, night | 182 | 0.911 | 0.546 | 1.866 | 2.575 | 0.785 | 0.007 |  | 77.1% | 86.6% |
| Noisy night, σ = 15 | 182 | 0.549 | 0.343 | 1.708 | 1.932 | 0.710 | 0.016 | 33.4% | 51.2% | 87.1% |
| Noisy night, σ = 25 | 182 | 0.460 | 0.268 | 1.612 | 1.764 | 0.667 | 0.017 | 24.2% | 38.2% | 87.5% |
| Noisy night, σ = 50 | 182 | 0.359 | 0.192 | 1.427 | 1.508 | 0.579 | 0.018 | 15.3% | 21.0% | 88.3% |

## Metrics

- **VIF, Qabf, SCD, MI, SSIM, Nabf:** metric chuẩn của image fusion, công thức trong `metrics.py`. SSIM và Nabf đã sửa hai lỗi của toolkit gốc nên không so trực tiếp với số trong paper khác.
- **Noise leakage:** fuse cùng một cảnh hai lần với noise khác nhau, đo phần khác biệt còn lại ở output. 0% là khử hết noise.
- **Detail retention:** xoá chi tiết nhỏ ở input, đo output thay đổi theo bao nhiêu. 100% là giữ hết detail.
- **Person saliency:** xác suất một pixel trên người sáng hơn nền xung quanh. 50% là chìm hẳn vào nền.

Ba metric cuối do nhóm tự định nghĩa, đo trên ảnh đêm.

## Sanity check

| Check | Value | |
|---|---|---|
| Training hoàn tất (epoch) | 80/80 | pass |
| Bước train bị NaN | 0 | pass |
| Output bị NaN (ảnh) | 0 | pass |
| Pixel bị tô đen sai | 0.00% | pass |
| Có dùng ảnh visible (detail retention > 15%) | 77% | pass |
| Có dùng ảnh infrared (person saliency > 54%) | 87% | pass |

Params: 1.43M. Inference: 306 ms/image (640×480, NVIDIA A10).
