# Ghi chép thí nghiệm và kiểm chứng

## Nguồn và phạm vi

Code được tách từ notebook trong workspace thành module import trực tiếp. Model CNN giữ tên tham số để nạp checkpoint đã train. Bộ chia giữ seed 0 với 7.032 train, 878 validation và 878 test nội bộ.

## Đối chiếu kết quả trong báo cáo

Các tệp dự đoán của thí nghiệm trên ảnh của đề được chấm theo cùng mã ảnh và bộ phận. Điểm dùng trong báo cáo được tổng hợp từ những tệp này. Số thập phân trong bảng là phần trăm, sai số chia cho cạnh dài của khung bao.

| Mô hình | Lượt | Đúng / 10.585 | PCK 5% | NME | Trung vị sai số |
|---|---:|---:|---:|---:|---:|
| CNN tọa độ | 1 | 4.425 | 41,80 | 8,05 | 5,90 |
| CNN heatmap | 1 | 7.948 | 75,09 | 4,72 | 2,85 |
| CNN heatmap | 2 | 8.153 | 77,02 | 4,46 | 2,69 |
| CNN heatmap | 6 | 8.256 | 78,00 | 4,31 | 2,62 |
| ResNet-18 heatmap | 1 | 8.961 | 84,66 | 3,28 | 2,27 |
| ResNet-18 heatmap | 2 | 9.161 | 86,55 | 3,08 | 2,16 |
| ResNet-18 heatmap | 6 | 9.213 | 87,04 | 2,99 | 2,10 |

Dùng `scripts/compare_plain_heads.py` và `scripts/compare_plain_resnet.py` để sinh dự đoán. Sau đó `scripts/report_metrics.py` ghép theo ID, bỏ mốc khuất và đối chiếu PCK với chương trình chấm. Bảng so sánh hai mạng dùng checkpoint ResNet-18 từ lần huấn luyện của nhóm. Cấu hình trong repo cho phép huấn luyện lại. Trọng số này được lưu riêng.

Trong lần chạy lại, CPU sử dụng số thực 32 bit, còn mã suy luận trên CUDA bật tính toán hỗn hợp với float16. Với cùng trọng số, tọa độ có thể chênh nhau, nhất là khi hai đỉnh heatmap có xác suất gần bằng nhau. Các điểm sát ngưỡng cũng có thể đổi từ đúng thành sai hoặc ngược lại. Không thay số liệu gốc bằng kết quả của lần kiểm tra này.

### Kiểm tra lại bằng CPU

Đã chạy lại suy luận từ trọng số trên đủ 878 ảnh xác thực và 878 ảnh kiểm tra. Bảng sau ghi số mốc đúng ở ngưỡng 5% trên 10.585 mốc kiểm tra, theo thứ tự số lượt.

| Mô hình | Lượt | Dự đoán đã lưu | Chạy lại CPU |
|---|---|---|---|
| CNN tọa độ | 1 | 4.425 | 4.424 |
| CNN heatmap | 1 / 2 / 6 | 7.948 / 8.153 / 8.256 | 7.948 / 8.159 / 8.255 |
| ResNet-18 heatmap | 1 / 2 / 6 | 8.961 / 9.161 / 9.213 | 8.961 / 9.161 / 9.212 |

Chênh lệch lớn nhất về tổng số đúng là 6 mốc ở CNN heatmap hai lượt. Số mốc thay đổi đúng/sai theo từng ảnh có thể lớn hơn vì các thay đổi ngược chiều bù cho nhau. Ví dụ, ở mốc lưng ảnh c03606, CNN tọa độ có sai số lần đầu 6,782 px và lần chạy CPU 6,761 px, nằm hai phía ngưỡng 6,77 px.

Hai notebook khảo sát dữ liệu và CNN, 20 kiểm thử tự động, lệnh tự kiểm của scorer và bước so sánh hai CNN trên demo đã chạy thành công. Phần kiểm tra huấn luyện trong lần rà soát này dùng tập nhỏ, gồm ba cấu hình chính, 16 cấu hình ML và các bước của `scripts/ablate_resnet.py`. Chưa huấn luyện lại toàn bộ thí nghiệm CUB ba seed.

## Khảo sát trước khi chốt mô hình

Các kết quả bên dưới ghi lại giai đoạn khảo sát ban đầu. Phiên bản nộp dùng các cấu hình CNN và ResNet-18 ở bảng trên.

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

## TV3 — Kiểm chứng trên CUB-200-2011

### Dữ liệu và khả năng tái lập

Workspace ban đầu chỉ có manifest chia tập. Lần chạy bổ sung dùng ảnh JPEG, bbox và tọa độ gốc từ [CUB-200-2011 do Caltech công bố](https://data.caltech.edu/records/65de6-vp158). Tệp `CUB_200_2011.tgz` có 1.150.585.339 byte, MD5 `97eceeb196236b17998738112f37df78`. Đã đối chiếu các bảng ảnh, bbox và tọa độ với [bản sao CUB](https://huggingface.co/datasets/pawlo2013/CUB/tree/main/CUB_200_2011) theo từng trường.

Thứ tự ảnh được suy ra từ ví dụ train và số nhãn nhìn thấy trong repo. Để tái tạo danh sách ảnh có nhãn theo thứ tự `c03001` đến `c11788`, dùng đoạn sau với Python 3.10.

```python
import random

# Chỉ lấy phần có nhãn phục vụ ba manifest nội bộ.
indices = list(range(1, 11789))
random.Random(20261023).shuffle(indices)
labeled = {f"c{i:05d}": j for i, j in enumerate(indices[3000:], start=3001)}
```

Với mỗi cặp, tra mã CUB trong `images.txt`, giữ nguyên JPEG dưới tên mới trong `data/raw/train/` và ghi kích thước ảnh, bbox từ `bounding_boxes.txt` cùng 15 bộ ba x/y/visible theo thứ tự part ID từ `parts/part_locs.txt` vào `data/raw/train.csv`. Không đổi tọa độ hay nén lại ảnh. Thứ tự này khớp hình minh họa train `c08025` (ảnh CUB 7678) và số nhãn test của từng bộ phận trong [bảng CNN](../results/metrics/convnext_sobel_heatmap_test_parts.csv). Chưa có ảnh và CSV do nhóm dùng ban đầu để đối chiếu từng byte. Không dùng dữ liệu public/private để chấm.

| Tập | Ảnh | Điểm nhìn thấy |
|---|---:|---:|
| Train | 7.032 | 84.360 |
| Validation | 878 | 10.466 |
| Test nội bộ | 878 | 10.585 |

### Lệnh và phạm vi kiểm chứng

```bash
python scripts/benchmark_classical.py --config configs/classical.yaml --data-dir data/raw
python -m unittest discover -s tests -v
```

Lần chạy CPU dùng Python 3.10, NumPy 2.2.6, pandas 2.3.3, OpenCV 4.14.0 và scikit-learn 1.7.2. PCA 160 chiều, seed mô hình 0, 8 luồng trích xuất đặc trưng. Cả 12 kiểm thử đều qua, gồm hai kiểm thử mới cho bảng lỗi, mặt nạ điểm khuất, ngưỡng PCK và chọn cấu hình bằng validation. PyTorch 2.1 trong môi trường này cảnh báo về cầu nối NumPy 2 khi import. Benchmark ML chạy bằng OpenCV, NumPy và scikit-learn, không dùng chuyển đổi tensor PyTorch.

### Kết quả kiểm chứng

[Benchmark đủ 16 cấu hình](../results/metrics/cub_replay/classical_benchmark.csv) chọn [k-NN có augmentation và tắt TTA](../results/metrics/cub_replay/classical_selection.json) trên validation (20,7529%). [Kết quả theo bộ phận](../results/metrics/cub_replay/classical_test_parts.csv) cộng lại được 2.240/10.585 điểm đúng trên test, tương ứng 21,1620%.

[Bảng TTA](../results/metrics/cub_replay/classical_tta_parts.csv) được lấy từ lần fit riêng k-NN cùng seed, PCA, augmentation và các phép biến đổi. Hai điểm test có và không TTA khớp với hai dòng tương ứng trong benchmark đầy đủ. Đã đối chiếu số đúng thay đổi trên từng bộ phận. Phiên bản CLI cập nhật xuất cả hai bảng trong cùng lượt chạy. Kiểm thử tích hợp dùng ảnh giả lập để kiểm tra hai tệp xuất cùng lúc.

Kết quả được lưu riêng trong `results/metrics/cub_replay/` vì chưa tái lập chính xác điểm cũ. Xem [phân tích sai số của TV3](report.md#phương-pháp-ml-truyền-thống).
