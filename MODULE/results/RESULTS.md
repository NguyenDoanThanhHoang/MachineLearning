# Results

Mọi metric đều tính so với ảnh gốc **sạch**. ↑ càng cao càng tốt, ↓ càng thấp càng tốt.

| Test set | Pairs | VIF ↑ | Qabf ↑ | SCD ↑ | MI ↑ | SSIM ↑ | Nabf ↓ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean, day + night | 361 | 0.928 | 0.627 | 1.708 | 3.487 | 0.709 | 0.025 |  |  |  |
| Clean, night | 182 | 1.007 | 0.600 | 1.771 | 2.797 | 0.768 | 0.021 |  | 100.3% | 88.7% |
| Noisy night, σ = 15 | 182 | 0.927 | 0.566 | 1.754 | 2.714 | 0.759 | 0.020 | 14.3% | 91.5% | 88.9% |
| Noisy night, σ = 25 | 182 | 0.899 | 0.550 | 1.745 | 2.682 | 0.755 | 0.021 | 12.0% | 87.4% | 89.0% |
| Noisy night, σ = 50 | 182 | 0.853 | 0.517 | 1.723 | 2.611 | 0.748 | 0.022 | 9.9% | 78.9% | 89.1% |

## Metrics

- **VIF, Qabf, SCD, MI, SSIM, Nabf:** metric chuẩn của image fusion, công thức trong `metrics.py`. SSIM và Nabf đã sửa hai lỗi của toolkit gốc nên không so trực tiếp với số trong paper khác.
- **Noise leakage:** fuse cùng một cảnh hai lần với noise khác nhau, đo phần khác biệt còn lại ở output. 0% là khử hết noise.
- **Detail retention:** xoá chi tiết nhỏ ở input, đo output thay đổi theo bao nhiêu. 100% là giữ hết detail.
- **Person saliency:** xác suất một pixel trên người sáng hơn nền xung quanh. 50% là chìm hẳn vào nền.

Ba metric cuối do nhóm tự định nghĩa, đo trên ảnh đêm.

## Sanity check

| Check | Value | |
|---|---|---|
| Training hoàn tất (epoch) | 900/900 | pass |
| Bước train bị NaN | 0 | pass |
| Output bị NaN (ảnh) | 0 | pass |
| Pixel bị tô đen sai | 0.52% | pass |
| Có dùng ảnh visible (detail retention > 15%) | 100% | pass |
| Có dùng ảnh infrared (person saliency > 54%) | 89% | pass |

Params: 16.09M. Inference: 427 ms/image (640×480, NVIDIA L40S).
