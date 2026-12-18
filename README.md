# Infrared–Visible Image Fusion under Night-time Noise

Course project (Machine Learning). Đánh giá các model image fusion khi ảnh visible ban đêm bị noise, với hai pipeline: **Direct** (đưa thẳng vào model) và **Denoise-then-Fuse** (lọc noise trước).

| Model | Paper | Status |
|---|---|---|
| [SIBA](SIBA/) | ICCV 2025 | done |
| [RPFNet](RPFNet/) | ACM MM 2025 | done |

Mỗi folder độc lập, có đủ code, checkpoint, training log và results. Lấy riêng một folder:

```bash
git clone --filter=blob:none --sparse https://github.com/NguyenDoanThanhHoang/MachineLearning.git
cd MachineLearning && git sparse-checkout set SIBA
```

Hoặc **Code → Download ZIP**, giải nén và lấy folder cần dùng.
