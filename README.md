# Infrared–Visible Image Fusion under Night-time Noise

Course project (Machine Learning). Đánh giá các model image fusion khi ảnh visible ban đêm bị noise, theo ba hướng: **Direct** (đưa thẳng vào model), **Denoise-then-Fuse** (lọc noise trước) và **Joint** (khử noise và fuse trong cùng một model).

| Model | Paper | Approach | Status |
|---|---|---|---|
| [SIBA](SIBA/) | ICCV 2025 | Direct, Denoise-then-Fuse | done |
| [RPFNet](RPFNet/) | ACM MM 2025 | Direct, Denoise-then-Fuse | done |
| [PCDFusion](PCDFusion/) | NeurIPS 2026 | Direct, Denoise-then-Fuse | done |
| [Deno-IF](Deno-IF/) | NeurIPS 2025 | Joint, không cần clean target | done |
| [DSPFusion](DSPFusion/) | IEEE TIP 2026 | Joint, dùng clean target | done |
| [MODULE](MODULE/) | NeurIPS 2026 | Joint, dùng clean target | done |

Mỗi folder độc lập, có đủ code, checkpoint, training log và results. Lấy riêng một folder:

```bash
git clone --filter=blob:none --sparse https://github.com/NguyenDoanThanhHoang/MachineLearning.git
cd MachineLearning && git sparse-checkout set SIBA
```

Hoặc **Code → Download ZIP**, giải nén và lấy folder cần dùng.
