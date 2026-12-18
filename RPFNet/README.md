# RPFNet: Infrared–Visible Image Fusion under Night-time Noise

Retrain [RPFNet](https://arxiv.org/pdf/2507.06735) (ACM MM 2025) from scratch trên dataset MSRS, rồi đánh giá độ bền (robustness) khi ảnh visible ban đêm bị noise.

![Qualitative result](results/qualitative.png)

## Overview

- **Task:** Infrared–Visible Image Fusion (IVIF). Input là một cặp ảnh infrared và visible, output là một ảnh fused giữ được cả target nóng (người, xe) lẫn scene detail.
- **Model:** RPFNet dùng residual giữa hai ảnh làm prior, fuse trong cả spatial domain và frequency domain (FFT).
- **Problem:** RPFNet được thiết kế và train trên ảnh sạch. Khi ảnh visible bị noise, model không phân biệt được noise với detail thật.
- **Approach:** giữ nguyên model, so sánh hai pipeline ở bước inference:
  - `Direct`: noisy visible + infrared → RPFNet
  - `Denoise-then-Fuse`: noisy visible → Non-Local Means (NLM) → RPFNet
- **Finding:** ở σ = 25, Denoise-then-Fuse giảm noise leakage từ 45% xuống 29%, VIF từ 0.443 lên 0.631, detail retention từ 76% lên 83%.

## Experimental Setup

| | |
|---|---|
| Training data | MSRS train split, 1,083 pairs, **không thêm noise** |
| Training config | from scratch, no pretrained weights; 100 epochs, batch 16, 3,383 patches 128×128, Adam lr 1e-3 (×0.5 ở epoch 20, 40, 60, 80) |
| Training cost | 38 phút trên NVIDIA A10 |
| Test data | MSRS test split: 361 clean pairs, và 182 night pairs thêm Gaussian noise σ = 15, 25, 50 vào ảnh visible |
| Denoiser | NLM, classical filter, không có tham số học |
| Khác paper gốc | train trên MSRS thay vì FLIR; thêm noisy test set và pipeline Denoise-then-Fuse |

## Results

182 cặp ảnh đêm, mọi metric tính so với ảnh gốc sạch.

| Test set | Pipeline | VIF ↑ | Qabf ↑ | SSIM ↑ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Direct | 0.917 | 0.537 | 0.772 | – | 94% | 87% |
| σ = 15 | Direct | 0.532 | 0.348 | 0.652 | 51% | 82% | 87% |
| σ = 15 | Denoise-then-Fuse | 0.697 | 0.425 | 0.751 | 33% | 87% | 88% |
| σ = 25 | Direct | 0.443 | 0.302 | 0.587 | 45% | 76% | 87% |
| σ = 25 | Denoise-then-Fuse | 0.631 | 0.383 | 0.732 | 29% | 83% | 88% |
| σ = 50 | Direct | 0.320 | 0.235 | 0.445 | 39% | 65% | 86% |
| σ = 50 | Denoise-then-Fuse | 0.532 | 0.318 | 0.693 | 23% | 71% | 89% |

Full metrics và định nghĩa: [Direct](results/RESULTS.md), [Denoise-then-Fuse](results_denoise/RESULTS.md).

## Quick Start

```bash
pip install -r requirements.txt   # cài PyTorch trước, đúng bản CUDA
python data.py                    # download MSRS (0.7 GB) và tạo noisy test set
python test.py                    # Direct: inference + evaluation
python test.py --denoise          # Denoise-then-Fuse
python train.py                   # retrain (đổi tên thư mục log/ trước)
```

Checkpoint đã train có sẵn ở `log/final.pth`. Không có GPU thì chạy trên Modal, xem hướng dẫn đầu file `modal_app.py`.

## Structure

```
RPFNet/
├── model.py, loss.py        network, loss functions
├── train.py, trainer.py     training
├── test.py, metrics.py      inference, evaluation
├── data.py                  dataset download, loading, noise
├── modal_app.py             cloud GPU (Modal)
├── log/                     checkpoint, training log, loss curve
├── results/                 Direct
└── results_denoise/         Denoise-then-Fuse
```

## Limitations

- **Không gọi `model.eval()` khi inference.** Theo code gốc, BatchNorm chuẩn hoá theo chính ảnh đang xử lý; gọi `eval()` làm metrics giảm mạnh.
- Noise là synthetic Gaussian, chưa thử với noise thật của camera.
- Metrics tính trên kênh luminance, không đánh giá màu.
- Kết quả từ một lần train (seed 0).

## Citation

Network và loss dựa trên code chính thức của paper.

```bibtex
@inproceedings{guan2025rpfnet,
  title     = {Residual Prior-driven Frequency-aware Network for Image Fusion},
  author    = {Guan, Zheng and Wang, Xue and Qian, Wenhua and Liu, Peng and Ma, Runzhuo},
  booktitle = {ACM Multimedia},
  year      = {2025}
}
```
