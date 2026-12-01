# Báo cáo Day 17 · Neural Network Architectures

**Người nộp:** Nguyễn Trung Hải · **MSSV:** 2A202603728.

**Thiết lập:** MNIST: 55.000 ảnh train, 5.000 validation, 10.000 test; 2 epoch/lượt; CPU, PyTorch 2.15.0+cpu. Mọi lượt dùng cùng số ảnh train. CSV được sinh trực tiếp bởi `train.py`; độ trễ đo batch 1 trên CPU. Ghi nhận: AI hỗ trợ triển khai TODO, chạy thí nghiệm và soạn báo cáo; hướng dẫn của Key Coach quyết định phạm vi sử dụng AI được phép.

## 1. MLP và CNN

Ở seed 0, MLP có 50.890 tham số, val 94.82%; CNN có 9.098 tham số, val 98.22%. CNN dùng ít tham số hơn 5.59 lần vì cùng kernel được áp dụng tại mọi vị trí, khai thác nét cục bộ. MLP gắn trọng số với từng tọa độ pixel. CNN vẫn nhạy với dịch ảnh: val giảm từ 98.22% xuống 61.52% khi dịch phải 4 pixel; pooling và head flatten chưa bảo đảm bất biến tịnh tiến.

## 2. Xáo pixel cố định

| Model, seed 0 | Val gốc (%) | Val xáo (%) | Test gốc (%) | Test xáo (%) |
|---|---:|---:|---:|---:|
| raw_mlp | 94.82 | 95.28 | 95.52 | 95.86 |
| cnn | 98.22 | 94.50 | 98.43 | 94.92 |

MLP vẫn học được ánh xạ khi cùng một hoán vị được áp dụng cho mọi ảnh; biến động nhỏ không chứng minh xáo pixel cải thiện mô hình. CNN mất quan hệ lân cận của các nét nên giảm rõ hơn. Mỗi lượt đều huấn luyện lại trên dạng ảnh tương ứng.

## 3. Thử từng thay đổi ở seed 0

| Model / config | Val (%) | Val shift4 (%) | Tham số | p95 (ms) | Train (s) |
|---|---:|---:|---:|---:|---:|
| cnn / w8-flatten | 98.22 | 61.52 | 9098 | 0.756 | 33.2 |
| cnn / w8-flatten-aug2 | 97.88 | 90.50 | 9098 | 0.848 | 34.0 |
| cnn / w8-flatten-bn | 98.16 | 63.94 | 9146 | 0.852 | 36.9 |
| lstm / default | 96.78 | 46.78 | 24714 | 0.591 | 11.6 |

Ba thay đổi riêng là augmentation ±2 pixel, BatchNorm và kiến trúc LSTM đọc 28 hàng ảnh. LSTM có nhiều tham số hơn CNN, huấn luyện nhanh hơn trên máy này nhưng val thấp hơn và chịu dịch kém; thời gian phụ thuộc kiến trúc, cách triển khai và phần cứng, không chỉ số tham số. BatchNorm thêm ít tham số và cải thiện nhẹ val shift4. Augmentation tăng mạnh khả năng chịu dịch với số tham số giữ nguyên.

## 4. Cấu hình chọn và kết quả ba seed

Chọn **model `cnn`, config `w8-flatten-aug2`** (`--model cnn --augment 2`, các tùy chọn khác mặc định). Ngưỡng val là 98.22% − 0,50 = 97.72%. Augmentation và BatchNorm đạt ngưỡng; LSTM không đạt. Augmentation có val shift4 cao nhất trong nhóm hợp lệ. Việc chọn chỉ dùng seed 0 và validation; test dùng để báo cáo sau khi chọn.

| Model / config, seeds 0–2 | Val (%) | Val shift4 (%) | Test (%) | Test shift2 (%) | Test shift4 (%) |
|---|---:|---:|---:|---:|---:|
| raw_mlp / default | 95.23 ± 0.41 | 27.96 ± 1.01 | 95.83 ± 0.34 | 72.16 ± 0.81 | 29.14 ± 1.05 |
| cnn / w8-flatten | 98.12 ± 0.16 | 60.35 ± 1.54 | 98.45 ± 0.09 | 95.26 ± 0.72 | 62.95 ± 1.17 |
| cnn / w8-flatten-aug2 | 97.95 ± 0.08 | 89.73 ± 1.37 | 98.49 ± 0.03 | 97.77 ± 0.13 | 91.09 ± 1.31 |

Các ô là trung bình ± độ lệch chuẩn mẫu (n=3; seed thay đổi cả khởi tạo và chia train/val). CNN chọn cải thiện test shift4 28.14 điểm phần trăm so với CNN gốc. Thời gian train trung bình: CNN gốc 33.17 ± 0.15 s; cấu hình chọn 34.10 ± 0.10 s. p95 từng lượt nằm trong CSV; các phép đo này chịu nhiễu hệ thống.

**Rủi ro thực tế:** dịch mạnh hơn, chữ số bị cắt, xoay, nền khác hoặc ảnh ngoài MNIST vẫn có thể làm giảm độ chính xác; ba seed và phép dịch phải chưa đại diện mọi tình huống. Không thực hiện bonus diffusion.
