# MODULE: Deep Unfolding Joint Restoration and Infrared–Visible Image Fusion

Retrain [MODULE](https://github.com/Meskend/MODULE) (NeurIPS 2026) from scratch trên dataset MSRS, rồi đánh giá trên ảnh visible ban đêm bị noise.

![Qualitative result](results/qualitative.png)

## Overview

- **Task:** Infrared–Visible Image Fusion (IVIF). Input là một cặp ảnh infrared và visible, output là một ảnh fused giữ được cả target nóng (người, xe) lẫn scene detail.
- **Model:** MODULE mở phẳng bài toán tối ưu thành `K = 3` vòng lặp xen kẽ giữa phục hồi ảnh (`NAFNet + Prompt`, `Di`/`Dv`, `Ni`/`Nv`) và hợp nhất ảnh (`DenseBlock + SE`, `Gi`/`Gv`, `FusionModel`) — tổng 16.09M tham số, 0% pretrained.
- **Approach:** joint supervised (khử noise và fuse đồng thời trong cùng một network, dùng ảnh MSRS gốc sạch làm ground truth). Inference một bước: noisy visible + infrared → MODULE → fused image.
- **Finding:** khử noise mạnh mà vẫn giữ rất tốt scene detail: noise leakage 9.9%–14.3%, detail retention 78.9%–91.5%, person saliency 88.9%–89.1%, VIF từ 0.927 (σ = 15) đến 0.853 (σ = 50).

## Experimental Setup

| | |
|---|---|
| Training data | MSRS train split, 1,083 pairs. Ảnh visible: 75% nhiễu Gauss σ 10–50 + 25% sạch; ảnh infrared: 50% sạch + 25% Gauss σ 5–30 + 25% nhiễu sọc; target là ảnh MSRS gốc sạch |
| Training config | from scratch, no pretrained weights; 900 epochs × 45 bước = 40,500 bước (ngang 39,600 bước trong code tác giả), batch 24, patch 64×64, Adam lr 1e-3, MultiStepLR `[15000, 25000]` (×0.1), grad clip 1.0 |
| Training cost | 2.85 giờ trên NVIDIA L40S (36.9 GB VRAM, 0 bước NaN) |
| Test data | MSRS test split: 361 clean pairs, và 182 night pairs thêm Gaussian noise σ = 15, 25, 50 vào ảnh visible |
| Khác paper gốc | (1) dùng đủ 1,083 cặp MSRS (paper dùng 800), 900 epochs để giữ tổng số bước ~40k; (2) noise visible σ 10–50 (paper dùng 5–30), cùng dải với DSPFusion và Deno-IF, bỏ blur và low-light giả lập; (3) loss và lịch học theo code công bố: có thêm SSIM loss, MultiStepLR, stage weights mặc định 0.1 + 0.1t; (4) gradient clipping 1.0 có hiệu lực thật (code gốc gọi trên iterator đã cạn nên không cắt); (5) tăng tốc bằng cuDNN, `bf16` và tính `Di`/`Dv` một lần mỗi bước, output của network vẫn trùng khớp code gốc |

## Results

182 cặp ảnh đêm, mọi metric tính so với ảnh gốc sạch.

| Test set | VIF ↑ | Qabf ↑ | SSIM ↑ | Noise leakage ↓ | Detail retention ↑ | Person saliency ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 1.007 | 0.600 | 0.768 | – | 100.3% | 88.7% |
| σ = 15 | 0.927 | 0.566 | 0.759 | 14.3% | 91.5% | 88.9% |
| σ = 25 | 0.899 | 0.550 | 0.755 | 12.0% | 87.4% | 89.0% |
| σ = 50 | 0.853 | 0.517 | 0.748 | 9.9% | 78.9% | 89.1% |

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
MODULE/
├── model.py, loss.py        deep unfolding network (K=3), loss functions
├── train.py, trainer.py     training
├── test.py, metrics.py      inference, evaluation
├── data.py                  dataset download, loading, noise
├── modal_app.py             cloud GPU (Modal)
├── log/                     checkpoint, training log, loss curve
└── results/                 scores, sample images
```

## Limitations

- Noise lúc test là synthetic Gaussian, chưa thử với noise thật của camera.
- Metrics tính trên kênh luminance, không đánh giá màu. Network train trên patch 64×64 nên khi chạy full-size, màu output hơi lệch về xanh.
- Kết quả từ một lần train (seed 0).

## Citation

Network và loss dựa trên code chính thức từ [Meskend/MODULE](https://github.com/Meskend/MODULE) ([arXiv](https://arxiv.org/abs/2611.27269)).

```bibtex
@inproceedings{deng2026module,
  title     = {MODULE: A Mutual-Promoting Deep Unfolding Framework Towards Degradation-Robust Multi-modal Image Fusion},
  author    = {Deng, Yunfei and Xu, Han and Ma, Jiayi and Liu, Guangcan},
  booktitle = {NeurIPS},
  year      = {2026}
}
```
