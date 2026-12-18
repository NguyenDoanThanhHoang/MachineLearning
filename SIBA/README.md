# SIBA: Infrared–Visible Image Fusion under Night-time Noise

Retrain [SIBA](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_The_Source_Image_is_the_Best_Attention_for_Infrared_and_ICCV_2025_paper.pdf) (ICCV 2025) from scratch trên dataset MSRS, rồi đánh giá độ bền (robustness) khi ảnh visible ban đêm bị noise.

![Qualitative result](results/qualitative.png)

## Overview

- **Task:** Infrared–Visible Image Fusion (IVIF). Input là một cặp ảnh infrared và visible, output là một ảnh fused giữ được cả target nóng (người, xe) lẫn scene detail.
- **Model:** SIBA dùng chính ảnh infrared và visible làm attention map cho nhau (cross-attention).
- **Problem:** SIBA được thiết kế và train trên ảnh sạch. Khi ảnh visible bị noise, model không phân biệt được noise với detail thật.
- **Approach:** giữ nguyên model, so sánh hai pipeline ở bước inference:
  - `Direct`: noisy visible + infrared → SIBA
  - `Denoise-then-Fuse`: noisy visible → Non-Local Means (NLM) → SIBA
- **Finding:** ở σ = 25, Denoise-then-Fuse giảm noise leakage từ 97% xuống 28%, VIF từ 0.310 lên 0.735, detail retention từ 92% xuống 86%.

## Experimental Setup

| | |
|---|---|
| Training data | MSRS train split, 1,083 pairs, **không thêm noise** |
| Training config | from scratch, no pretrained weights; 60 epochs, batch 4, patch 128×128, Adam lr 1e-4 (×0.5 mỗi 25 epochs) |
| Training cost | 22 phút trên NVIDIA A10 |
| Test data | MSRS test split: 361 clean pairs, và 182 night pairs thêm Gaussian noise σ = 15, 25, 50 vào ảnh visible |
| Denoiser | NLM, classical filter, không có tham số học |
| Khác paper gốc | không dùng thêm 200 cặp RoadScene để train; thêm noisy test set và pipeline Denoise-then-Fuse |

## Results

182 cặp ảnh đêm, mọi metric tính so với ảnh gốc sạch.

| Test set | Pipeline | VIF ↑ | Qabf ↑ | SSIM ↑ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Direct | 1.154 | 0.698 | 0.770 | – | 97% | 87% |
| σ = 15 | Direct | 0.485 | 0.362 | 0.460 | 91% | 95% | 84% |
| σ = 15 | Denoise-then-Fuse | 0.867 | 0.544 | 0.746 | 30% | 90% | 87% |
| σ = 25 | Direct | 0.310 | 0.259 | 0.268 | 97% | 92% | 81% |
| σ = 25 | Denoise-then-Fuse | 0.735 | 0.478 | 0.710 | 28% | 86% | 87% |
| σ = 50 | Direct | 0.173 | 0.154 | 0.101 | 100% | 84% | 73% |
| σ = 50 | Denoise-then-Fuse | 0.442 | 0.336 | 0.574 | 26% | 73% | 85% |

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
SIBA/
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
@inproceedings{wang2025siba,
  title     = {The Source Image is the Best Attention for Infrared and Visible Image Fusion},
  author    = {Wang, Song and Han, Xie and Kuang, Liqun and others},
  booktitle = {ICCV},
  year      = {2025}
}
```
