# DSPFusion: Dual-Prior Joint Denoising and Infrared–Visible Image Fusion

Retrain [DSPFusion](https://github.com/Linfeng-Tang/DSPFusion) (IEEE TIP 2026) from scratch trên dataset MSRS, rồi đánh giá trên ảnh visible ban đêm bị noise.

![Qualitative result](results/qualitative.png)

## Overview

- **Task:** Infrared–Visible Image Fusion (IVIF). Input là một cặp ảnh infrared và visible, output là một ảnh fused giữ được cả target nóng (người, xe) lẫn scene detail.
- **Model:** DSPFusion kết hợp hai bộ mã hoá prior — **Degradation Prior (DP)** nhận diện kiểu hỏng và **Semantic Prior (SP)** nắm nội dung cảnh sạch — hướng dẫn mạng phục hồi và hợp nhất (14.01M tham số). Giai đoạn 2 dùng diffusion model (DM) để tự dự đoán semantic prior từ ảnh hỏng lúc inference.
- **Approach:** joint supervised (khử noise và fuse trong cùng một network, dùng ảnh MSRS gốc sạch làm ground truth). Inference một bước: noisy visible + infrared → DSPFusion → fused image.
- **Finding:** khử noise mạnh mà vẫn giữ được scene detail ở cả ba mức noise: VIF từ 0.962 (σ = 15) đến 0.898 (σ = 50), noise leakage 8.8%–12.3%, detail retention 73.1%–84.6%, person saliency 87.5%–88.0%.

## Experimental Setup

| | |
|---|---|
| Training data | MSRS train split, 1,083 pairs. Thêm nhiễu ngẫu nhiên vào ảnh visible (Gauss + Poisson, σ 10–50) và ảnh infrared (sạch, nhiễu hạt, sọc, nhạt tương phản); target là ảnh MSRS gốc sạch |
| Training config | from scratch, no pretrained weights; 2 giai đoạn × 25 epochs × 1,000 bước = 25,000 bước/giai đoạn, AdamW lr 2e-4 → 1e-6 (cosine), batch 4 (224×224) → batch 3 (256×256) |
| Training cost | ~2.90 giờ tổng trên NVIDIA H100 (Giai đoạn 1: 1.88h, Giai đoạn 2: 1.02h) |
| Test data | MSRS test split: 361 clean pairs, và 182 night pairs thêm Gaussian noise σ = 15, 25, 50 vào ảnh visible |
| Khác paper gốc | (1) Dùng ảnh MSRS gốc làm target thay vì ảnh làm sáng bởi QuadPrior (Stable Diffusion, vi phạm luật 0% pretrained); (2) Số bước mỗi giai đoạn giảm một nửa vì tập train nhỏ bằng một nửa (1,083 so với 2,210 cảnh); (3) Nhiễu visible σ 10–50 ngang với Deno-IF và bỏ các lỗi mưa/sương/loá ngoài phạm vi đề tài |

## Results

182 cặp ảnh đêm, mọi metric tính so với ảnh gốc sạch.

| Test set | VIF ↑ | Qabf ↑ | SSIM ↑ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 1.125 | 0.687 | 0.781 | – | 94.9% | 87.2% |
| σ = 15 | 0.962 | 0.600 | 0.776 | 12.3% | 84.6% | 87.5% |
| σ = 25 | 0.938 | 0.584 | 0.774 | 10.5% | 81.1% | 87.7% |
| σ = 50 | 0.898 | 0.549 | 0.769 | 8.8% | 73.1% | 88.0% |

Full metrics và định nghĩa: [RESULTS.md](results/RESULTS.md). Loss curves: [giai đoạn 1](log/giai-doan-1/bieu_do.png), [giai đoạn 2](log/giai-doan-2/bieu_do.png).

## Quick Start

```bash
pip install -r requirements.txt   # cài PyTorch trước, đúng bản CUDA
python data.py                    # download MSRS (0.7 GB) và tạo noisy test set
python test.py                    # inference + evaluation
python train.py                   # retrain (gọi 2 lần cho 2 giai đoạn; đổi tên log/ trước)
```

Checkpoint đã train có sẵn ở `log/final.pth`. Không có GPU thì chạy trên Modal, xem hướng dẫn đầu file `modal_app.py`.

## Structure

```
DSPFusion/
├── model.py, loss.py        network (G, DP, SP, DM), loss functions
├── train.py, trainer.py     2-stage training
├── test.py, metrics.py      inference, evaluation
├── data.py                  dataset download, loading, noise
├── modal_app.py             cloud GPU (Modal)
├── log/                     final.pth, giai-doan-1/, giai-doan-2/
└── results/                 scores, sample images
```

## Limitations

- Noise lúc test là synthetic Gaussian, chưa thử với noise thật của camera.
- Metrics tính trên kênh luminance, không đánh giá màu.
- Kết quả từ một lần train (seed 0).

## Citation

Network và loss dựa trên code chính thức của paper ([arXiv](https://arxiv.org/abs/2503.23355)).

```bibtex
@article{tang2026dspfusion,
  title   = {DSPFusion: Image Fusion via Degradation and Semantic Dual-Prior Guidance},
  author  = {Tang, Linfeng and Li, Chunyu and Wang, Yeda and Wang, Guoqing and Yuan, Yixuan and Ma, Jiayi},
  journal = {IEEE Transactions on Image Processing},
  volume  = {35},
  pages   = {6331--6345},
  year    = {2026},
  doi     = {10.1109/TIP.2026.3700938}
}
```
