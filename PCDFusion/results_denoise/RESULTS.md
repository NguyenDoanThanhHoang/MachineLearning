# Results: Denoise-then-Fuse (NLM → model)

Mọi metric đều tính so với ảnh gốc **sạch**. ↑ càng cao càng tốt, ↓ càng thấp càng tốt.

| Test set | Pairs | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean, day + night | 361 | 1.051 | 0.722 | 1.696 | 4.411 | 0.698 | 0.014 |  |  |  |
| Clean, night | 182 | 1.130 | 0.704 | 1.777 | 3.317 | 0.759 | 0.014 |  | 95.9% | 86.6% |
| Noisy night, σ = 15 | 182 | 0.898 | 0.573 | 1.728 | 2.613 | 0.729 | 0.021 | 29.4% | 89.2% | 87.0% |
| Noisy night, σ = 25 | 182 | 0.799 | 0.516 | 1.668 | 2.354 | 0.688 | 0.029 | 27.7% | 85.0% | 87.2% |
| Noisy night, σ = 50 | 182 | 0.596 | 0.410 | 1.509 | 1.870 | 0.566 | 0.049 | 24.9% | 72.6% | 87.4% |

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
| Pixel bị tô đen sai | 0.00% | pass |
| Có dùng ảnh visible (detail retention > 15%) | 96% | pass |
| Có dùng ảnh infrared (person saliency > 54%) | 87% | pass |

Params: 4.60M. Inference: 386 ms/image (640×480, NVIDIA A10).
