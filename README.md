# Hợp nhất ảnh nhiệt và ảnh thường bị nhiễu cho giám sát ban đêm

Mỗi thư mục là một mô hình, **độc lập hoàn toàn**: kéo một thư mục về là đủ code, trọng số, nhật ký huấn luyện và bảng điểm của chính nó.

| Thư mục | Mô hình | Tình trạng |
|---|---|---|
| [SIBA](SIBA/) | lấy ảnh nhiệt làm bản đồ chú ý, chỉ biết ghép | xong |
| [RPFNet](RPFNet/) | siêu nhẹ, chỉ biết ghép | xong |

Chỉ lấy một thư mục, ví dụ SIBA:

```bash
git clone --filter=blob:none --sparse https://github.com/NguyenDoanThanhHoang/MachineLearning.git
cd MachineLearning
git sparse-checkout set SIBA
```

Hoặc bấm **Code**, **Download ZIP**, giải nén rồi lấy thư mục cần dùng.
