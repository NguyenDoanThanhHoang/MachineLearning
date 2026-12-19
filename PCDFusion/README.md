# PCDFusion: Infrared–Visible Image Fusion under Night-time Noise

Retrain [PCDFusion](https://github.com/BIT-RuiLiu/PCDFusion) (NeurIPS 2026) from scratch trên dataset MSRS, rồi đánh giá độ bền (robustness) khi ảnh visible ban đêm bị noise.

![Qualitative result](results/qualitative.png)

## Overview

- **Task:** Infrared–Visible Image Fusion (IVIF). Input là một cặp ảnh infrared và visible, output là một ảnh fused giữ được cả target nóng (người, xe) lẫn scene detail.
- **Model:** PCDFusion fuse theo ba bước Proposal → Context → Detail: giữ vùng nhiệt đáng tin, sửa vùng visible hỏng sáng, rồi thêm detail từ infrared; trọng số từng vùng tính theo Bayesian posterior.
- **Problem:** PCDFusion được thiết kế và train trên ảnh sạch. Khi ảnh visible bị noise, model không phân biệt được noise với detail thật.
- **Approach:** giữ nguyên model, so sánh hai pipeline ở bước inference:
  - `Direct`: noisy visible + infrared → PCDFusion
  - `Denoise-then-Fuse`: noisy visible → Non-Local Means (NLM) → PCDFusion
- **Finding:** ở σ = 25, Denoise-then-Fuse giảm noise leakage từ 95% xuống 28%, VIF từ 0.297 lên 0.799, detail retention từ 92% xuống 85%.

## Experimental Setup

| | |
|---|---|
| Training data | MSRS train split, 1,083 pairs, **không thêm noise** |
| Training config | from scratch, no pretrained weights; 200 epochs, batch 16, crop 256×256, AdamW lr 2e-4 → 1e-6 (cosine), weight decay 1e-4, grad clip 1.0 |
| Training cost | 1.28 giờ trên NVIDIA L40S |
| Test data | MSRS test split: 361 clean pairs, và 182 night pairs thêm Gaussian noise σ = 15, 25, 50 vào ảnh visible |
| Denoiser | NLM, classical filter, không có tham số học |
| Khác paper gốc | train đúng config của tác giả, chỉ khác: `bf16` thay cho `fp16`, seed 0, lấy checkpoint của epoch cuối; thêm noisy test set và pipeline Denoise-then-Fuse |

## Results

182 cặp ảnh đêm, mọi metric tính so với ảnh gốc sạch.

| Test set | Pipeline | VIF ↑ | Qabf ↑ | SSIM ↑ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Direct | 1.130 | 0.704 | 0.759 | – | 96% | 87% |
| σ = 15 | Direct | 0.432 | 0.348 | 0.450 | 92% | 94% | 84% |
| σ = 15 | Denoise-then-Fuse | 0.898 | 0.573 | 0.729 | 29% | 89% | 87% |
| σ = 25 | Direct | 0.297 | 0.259 | 0.275 | 95% | 92% | 81% |
| σ = 25 | Denoise-then-Fuse | 0.799 | 0.516 | 0.688 | 28% | 85% | 87% |
| σ = 50 | Direct | 0.175 | 0.161 | 0.109 | 97% | 83% | 76% |
| σ = 50 | Denoise-then-Fuse | 0.596 | 0.410 | 0.566 | 25% | 73% | 87% |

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
PCDFusion/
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

- Noise là synthetic Gaussian, chưa thử với noise thật của camera.
- Metrics tính trên kênh luminance, không đánh giá màu.
- Kết quả từ một lần train (seed 0).

## Citation

Network và loss dựa trên code chính thức của paper.

```bibtex
@inproceedings{liu2026pcdfusion,
  title     = {PCDFusion: Proposal-Context-Detail Bayesian Rendering for Infrared-Visible Image Fusion},
  author    = {Liu, Rui and Gu, Lin and Li, Hesong and Fu, Ying},
  booktitle = {NeurIPS},
  year      = {2026}
}
```
