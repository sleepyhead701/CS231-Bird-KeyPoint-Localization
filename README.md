# Định vị 15 điểm mốc trên cơ thể chim trong ảnh RGB

Đồ án CS231 nhận ảnh RGB và khung bao của một con chim, trả về 15 cặp tọa độ trên ảnh gốc. Mỗi mốc nhìn thấy được tính đúng nếu khoảng cách đến nhãn không vượt quá 5% cạnh dài của khung bao (PCK@0,05).

## Xem demo với hai CNN đã huấn luyện

Dùng Python 3.12 và Git. Chạy các lệnh PowerShell dưới đây trên bản clone mới. Hai tệp trọng số được lấy từ nhánh `demo-streamlit` đã có trên GitHub. Ảnh mẫu đã đi kèm mã nguồn nên có thể mở demo ngay cả khi chưa có bộ dữ liệu của môn học.

```powershell
git clone https://github.com/sleepyhead701/bird-keypoint-localization.git
cd bird-keypoint-localization
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
git restore --source=origin/demo-streamlit --worktree -- outputs/checkpoints/plain_cnn_regression.pt outputs/checkpoints/plain_cnn_heatmap.pt
python -m streamlit run app.py
```

Nếu tải mã nguồn bằng ZIP, tải hai tệp `plain_cnn_regression.pt` và `plain_cnn_heatmap.pt` từ [thư mục trọng số](https://github.com/sleepyhead701/bird-keypoint-localization/tree/demo-streamlit/outputs/checkpoints) rồi đặt trong `outputs/checkpoints/`. Bỏ qua lệnh `git restore` nếu đã có trọng số ở đó.

Chọn ảnh mẫu, kiểm tra khung và bấm **Chạy model**. Mục **So sánh model** hiển thị hai cách dự đoán trên cùng ảnh. Nếu có dữ liệu gốc, chọn **Bộ dữ liệu có GT**, tập `test`, mã `c10308` và tắt TTA. CNN tọa độ đúng 5/11 mốc, CNN heatmap đúng 10/11.

Nút **Tự tìm chim** dùng Faster R-CNN đã huấn luyện trên COCO của torchvision và cần tải trọng số ở lần đầu. Trong các thí nghiệm của nhóm, khung bao lấy từ đề. Ảnh trong `samples/` lấy từ [imagenet-sample-images](https://github.com/EliSchwartz/imagenet-sample-images), bản quyền thuộc người chụp. Kiểm tra quyền sử dụng trước khi công khai ảnh.

## Kết quả trong báo cáo

Từ 8.788 ảnh có nhãn, nhóm cố định 7.032 ảnh huấn luyện, 878 ảnh xác thực và 878 ảnh kiểm tra nội bộ. Bảng này dùng ảnh của đề, seed 0, chỉ chấm 10.585 mốc nhìn thấy trên tập kiểm tra nội bộ. 3.000 ảnh Test của đề dùng để xuất dự đoán.

| Phương pháp | Lượt/ảnh | Mốc đúng | PCK@0,05 |
|---|---:|---:|---:|
| HOG + Lab + PCA + k-NN có tăng cường | 6 | 2.289 | 21,62% |
| CNN hồi quy tọa độ | 1 | 4.425 | 41,80% |
| CNN heatmap | 1 | 7.948 | 75,09% |
| CNN heatmap | 2 | 8.153 | 77,02% |
| CNN heatmap | 6 | 8.256 | 78,00% |
| ResNet-18 heatmap | 1 | 8.961 | 84,66% |
| ResNet-18 heatmap | 2 | 9.161 | 86,55% |
| ResNet-18 heatmap | 6 | 9.213 | **87,04%** |

Xem [phương pháp và phân tích lỗi](docs/report.md) và [nhật ký thí nghiệm](docs/experiment_log.md). Kết quả trên CUB phục dựng được ghi riêng. Các cấu hình khảo sát trước đây vẫn được lưu để đối chiếu. Dùng các lệnh dưới đây cho phiên bản báo cáo cuối kỳ.

## Dữ liệu và môi trường

Chạy từ gốc repo. Mặc định `train.csv` và thư mục `train/` nằm ở thư mục cha. Xem [cấu trúc dữ liệu](data/README.md) và [bộ chia cố định](data/splits). Nếu lưu ảnh ở nơi khác, thêm `--data-dir "D:\du_lieu_chim"` vào lệnh huấn luyện, chấm điểm hoặc so sánh. Đường dẫn trong YAML tính từ gốc repo. Đường dẫn truyền trên dòng lệnh tính từ thư mục hiện hành.

Các lệnh CNN tự chọn CUDA khi khả dụng. Có thể dùng `--device cpu`. Với GPU, cài cặp PyTorch 2.9 và torchvision 0.24 phù hợp với thiết bị. Lần đầu huấn luyện đầy đủ ResNet-18 cần tải trọng số ImageNet.

## Huấn luyện và đánh giá

```powershell
python scripts/train_cnn.py --config configs/cnn_plain_regression.yaml
python scripts/train_cnn.py --config configs/cnn_plain.yaml
python scripts/train_cnn.py --config configs/cnn_resnet18_heatmap.yaml
python scripts/benchmark_classical.py --config configs/classical.yaml
```

Ba mạng chạy 14 epoch và chọn checkpoint theo PCK xác thực. Mỗi lệnh trên hỗ trợ `--smoke` để thử trên tập nhỏ. Bản chạy thử được lưu riêng, không dùng làm kết quả báo cáo. Chỉ dùng `--force` với lệnh train khi muốn ghi đè trọng số cùng tên.

| Cấu hình | Tệp trọng số do lệnh train tạo |
|---|---|
| CNN tọa độ | `outputs/cnn_heads/checkpoints/plain_cnn_regression.pt` |
| CNN heatmap | `outputs/cnn_plain/checkpoints/plain_cnn_heatmap.pt` |
| ResNet-18 | `outputs/cnn_resnet18/checkpoints/resnet18_heatmap.pt` |

Khi có cả hai bản, lệnh dự đoán và demo ưu tiên trọng số vừa huấn luyện, sau đó mới tìm trong `outputs/checkpoints/`. Trọng số ResNet-18 cần huấn luyện hoặc cung cấp riêng. Hai trọng số từ nhánh demo đủ cho lệnh so sánh hai đầu CNN.

```powershell
python scripts/predict.py --config configs/cnn_plain.yaml --evaluate test --tta multiscale
python scripts/compare_plain_heads.py --device auto
python scripts/compare_plain_resnet.py --device auto
python scripts/report_metrics.py --split test
```

- `predict.py` hỗ trợ `--checkpoint` và `--evaluate validation`. Bỏ `--evaluate` để xuất ZIP dự đoán cho những tập có trong `test_splits`. Heatmap hỗ trợ `none`, `flip`, `multiscale` tương ứng 1, 2 và 6 lượt. CNN tọa độ hỗ trợ `none` và `flip`.
- `compare_plain_heads.py` so sánh CNN tọa độ và heatmap một lượt, lưu trong `outputs/cnn_heads/metrics/`.
- `compare_plain_resnet.py` chấm hai mạng heatmap với ba chế độ TTA, lưu trong `outputs/cnn_plain/metrics/`. Dùng `--resnet DUONG_DAN_PT` nếu có sẵn checkpoint ở vị trí khác.
- `report_metrics.py` đọc kết quả của cả hai lệnh so sánh. Tệp `test_report.csv` trong thư mục kết quả CNN heatmap có PCK ở ngưỡng 2,5%, 5%, 10%, NME, trung vị sai số chuẩn hóa và số mốc đổi đúng/sai khi bật TTA. Các tỉ lệ trong CSV ở dạng thập phân. Dùng `--split validation` để lập bảng xác thực.
- `benchmark_classical.py` chạy 16 cấu hình của Ridge, RBF–Nyström, k-NN và Extra Trees. Kết quả, cấu hình chọn trên xác thực và phân tích từng mốc nằm trong `outputs/metrics/`.

## Thí nghiệm bổ sung với ResNet-18

Để thử riêng tác động của cắt ảnh, heatmap, tăng cường, TTA và khởi tạo ImageNet, dùng [ablate_resnet.py](scripts/ablate_resnet.py). Cần dữ liệu đã chuẩn hóa theo [định dạng của đề](data/README.md), đúng mã ảnh trong `data/splits/`. Ví dụ dưới đây chọn ba seed mới cho huấn luyện, giữ nguyên danh sách ảnh.

```powershell
python scripts/ablate_resnet.py --data-dir .. --seeds 0 --smoke
python scripts/ablate_resnet.py --data-dir .. --seeds 0 1 2
```

Lệnh đầu kiểm tra luồng xử lý trên tập nhỏ. Lệnh sau huấn luyện 5 mô hình mỗi seed trong 15 epoch. Cấu hình có TTA dùng lại trọng số của cấu hình tăng cường. Xem kết quả từng lần và trung bình trong `outputs/resnet_ablation/full/`. Dùng `--output-dir` khác cho lần thử mới.

Đây là mã chạy đối chứng bổ sung. Mốc 87,40% trong thí nghiệm cũ dùng ảnh CUB phục dựng và lấy trung bình ba seed. Không có đầy đủ dữ liệu đầu vào và nhật ký từng seed của lần đó. Khi `--data-dir ..` trỏ đến ảnh của đề, kết quả là phép đo mới trên ảnh của đề.

## Mã nguồn và kiểm thử

- [Notebook khảo sát](notebooks/01_data_exploration.ipynb), [đối chiếu CNN](notebooks/02_cnn_experiments.ipynb) và [benchmark ML](notebooks/03_classical_benchmark.ipynb) dùng chung các module bên dưới.
- [Dữ liệu](src/data) đọc nhãn, cắt ảnh, chuẩn hóa và biến đổi tọa độ.
- [CNN](src/cnn) gồm kiến trúc, huấn luyện, giải mã heatmap và TTA.
- [ML truyền thống](src/classical) gồm trích HOG, Lab, PCA và bốn mô hình.
- [Đánh giá](src/evaluation) tính điểm bằng chương trình chấm của đề.
- [Phân công và nguồn mã](docs/contributions.md) ghi phạm vi các phần việc của nhóm.

```powershell
python -m unittest discover -s tests -v
python src/evaluation/scorer.py --selftest
```

Mã nguồn được phát triển từ notebook mẫu và các thí nghiệm có hỗ trợ AI. Dữ liệu gốc, môi trường Python, nhật ký và tệp đầu ra mới được giữ cục bộ.
