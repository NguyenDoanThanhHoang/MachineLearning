# Deno-IF: Joint Denoising and Infrared–Visible Image Fusion without Clean Targets

Retrain [Deno-IF](https://github.com/hanna-xu/Deno-IF) (NeurIPS 2025) from scratch trên dataset MSRS, rồi đánh giá trên ảnh visible ban đêm bị noise.

![Qualitative result](results/qualitative.png)

## Overview

- **Task:** Infrared–Visible Image Fusion (IVIF). Input là một cặp ảnh infrared và visible, output là một ảnh fused giữ được cả target nóng (người, xe) lẫn scene detail.
- **Model:** Deno-IF khử noise và fuse trong cùng một network: self-attention phục hồi từng ảnh, cross-attention ghép thông tin giữa hai ảnh.
- **Problem:** ngoài thực tế không có bản sạch của một bức ảnh đã bị noise, nên không có clean target để train kiểu supervised.
- **Approach:** unsupervised. Convolutional low-rank optimization tách thành phần sạch ra từ chính ảnh noisy để làm pseudo-clean target, network học theo target đó. Inference chỉ một bước: noisy visible + infrared → Deno-IF → fused image.
- **Finding:** model tự khử mạnh hơn khi noise tăng: noise leakage giảm từ 33% (σ = 15) xuống 15% (σ = 50). Person saliency giữ ở 87%–88% ở mọi mức noise. Đổi lại, detail retention giảm từ 51% xuống 21%, vì pseudo-clean target đã mất một phần texture.

## Experimental Setup

| | |
|---|---|
| Training data | MSRS train split, 1,083 pairs. Thêm noise ngẫu nhiên vào cả hai ảnh (Gaussian σ 10–50 hoặc speckle), **không dùng ảnh sạch làm target** |
| Training config | from scratch, no pretrained weights; 80 epochs, batch 4, patch 128×128, Adam lr 2e-4 (×0.995 mỗi epoch) |
| Training cost | 2.2 giờ trên NVIDIA H100 |
| Test data | MSRS test split: 361 clean pairs, và 182 night pairs thêm Gaussian noise σ = 15, 25, 50 vào ảnh visible |
| Khác paper gốc | train trên MSRS thay vì LLVIP + M3FD; loss tính trên output chưa clamp về 0–1 để tránh pixel đen; chặn activation ở 30 để tránh NaN; low-rank optimization viết lại bằng phép nhân ma trận cho nhanh |

## Results

182 cặp ảnh đêm, mọi metric tính so với ảnh gốc sạch.

| Test set | VIF ↑ | Qabf ↑ | SSIM ↑ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0.911 | 0.546 | 0.785 | – | 77% | 87% |
| σ = 15 | 0.549 | 0.343 | 0.710 | 33% | 51% | 87% |
| σ = 25 | 0.460 | 0.268 | 0.667 | 24% | 38% | 87% |
| σ = 50 | 0.359 | 0.192 | 0.579 | 15% | 21% | 88% |

Full metrics và định nghĩa: [RESULTS.md](results/RESULTS.md). Loss curve: [bieu_do.png](log/bieu_do.png).

## Quick Start

```bash
pip install -r requirements.txt   # cài PyTorch trước, đúng bản CUDA
python data.py                    # download MSRS (0.7 GB) và tạo noisy test set
python test.py                    # inference + evaluation
python train.py                   # retrain (đổi tên thư mục log/ trước)
```

Checkpoint đã train có sẵn ở `log/final.pth`. Không có GPU thì chạy trên Modal, xem hướng dẫn đầu file `modal_app.py`.

## Structure

```
Deno-IF/
├── model.py, loss.py        network, loss functions
├── train.py, trainer.py     training
├── test.py, metrics.py      inference, evaluation
├── data.py                  dataset download, loading, noise
├── modal_app.py             cloud GPU (Modal), tách riêng, không cần khi có GPU
├── log/                     checkpoint, training log, loss curve
└── results/                 scores, sample images
```

## Limitations

- Noise là synthetic Gaussian, chưa thử với noise thật của camera.
- Metrics tính trên kênh luminance, không đánh giá màu.
- Kết quả từ một lần train (seed 0).

## Citation

Network và loss dựa trên code chính thức của paper.

```bibtex
@inproceedings{xu2025denoif,
  title     = {Deno-IF: Unsupervised Noisy Visible and Infrared Image Fusion Method},
  author    = {Xu, Han and Li, Yuyang and Deng, Yunfei and Ma, Jiayi and Liu, Guangcan},
  booktitle = {NeurIPS},
  year      = {2025}
}
```
