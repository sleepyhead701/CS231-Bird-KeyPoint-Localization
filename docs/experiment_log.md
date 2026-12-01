# Ghi chép thí nghiệm và kiểm chứng

## Nguồn và phạm vi

Code được tách từ notebook trong workspace thành module import trực tiếp. Model CNN giữ tên tham số để nạp checkpoint đã train. Bộ chia giữ seed 0 với 7.032 train, 878 validation và 878 test nội bộ.

## Kết quả chạy lại qua module

| Pipeline | Cấu hình | PCK test nội bộ |
|---|---|---|
| ConvNeXt-Tiny heatmap | Sobel, augmentation mạnh, TTA đa tỉ lệ | 89,5890% |
| k-NN | HOG/Lab/PCA, augmentation, TTA | 21,6249% |

CNN dùng checkpoint cũ và chạy lại inference trên toàn bộ test nội bộ. ML truyền thống được fit lại đầy đủ, so sánh 16 tổ hợp model/augmentation/TTA. Validation chọn k-NN với augmentation và TTA, đạt 21,6988%. Điểm CNN validation kiểm tra trong notebook là 89,8624%.

Dữ liệu chi tiết ở [bảng CNN](../results/metrics/cnn_final.csv), [bảng ML](../results/metrics/classical_benchmark.csv) và [điểm từng bộ phận](../results/metrics/convnext_sobel_heatmap_test_parts.csv).

## Kiểm tra refactor

- Ba notebook chạy từ đầu đến cuối bằng kernel Jupyter và đã lưu output.
- 10 kiểm tra hồi quy đã qua, gồm manifest split, affine/TTA, visibility, PCK, k-NN với tập train nhỏ và schema checkpoint.
- Selftest của scorer gốc đã qua, scorer được giữ nguyên byte so với bản cung cấp.
- Bảy checkpoint CNN cũ nạp strict và forward thành công. Output hồi quy có 30 số, output heatmap có shape 15 × 40 × 40.
- Train smoke một epoch cho ResNet-18 hồi quy và ConvNeXt-Tiny Sobel chạy qua forward/backward, chọn checkpoint và lưu history.
- ZIP mới tạo bằng CNN có đủ 18.000 điểm public và 27.000 điểm private, mỗi ZIP chứa một submission.csv.
- Bản source gồm CNN và các mô hình ML truyền thống. Thí nghiệm khác trong workspace nằm ngoài repository này.

Các lượt smoke chỉ kiểm tra vận hành. Điểm benchmark CNN ở trên lấy từ inference bằng checkpoint đã có. Các kết quả này thuộc bộ chia đã dùng trong khảo sát trước.

## Môi trường kiểm chứng

Python 3.12, PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128, NumPy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0, OpenCV 4.10.0, PyYAML 6.0.2. GPU NVIDIA RTX 4050 Laptop 6 GB. CPU fallback được kiểm tra qua các kiểm tra hồi quy.

## Ghi chép các lượt tiếp theo

Mỗi lượt mới cần lưu model, cấu hình, seed, manifest split, checkpoint, validation, test nội bộ và phạm vi đo tốc độ. Dùng validation để chọn cấu hình trước khi chấm test nội bộ. Điểm public/private chính thức cần nhãn do bên chấm cung cấp.
