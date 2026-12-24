# Bird keypoint localization

Đồ án định vị 15 bộ phận của chim bằng CNN và ML truyền thống. Đầu vào gồm ảnh và bounding box, đầu ra là tọa độ trên ảnh gốc. Metric là PCK@0,05 trên các điểm nhìn thấy.

## Cấu trúc

- `src/data/` đọc dữ liệu, giữ bộ chia cố định, crop và augmentation.
- `src/cnn/` chứa ResNet-18, EfficientNet-B2, ConvNeXt-Tiny, heatmap, Sobel, train và TTA.
- `src/classical/` chứa HOG/Lab, Ridge, RBF–Nyström, k-NN và Extra Trees.
- `src/evaluation/` chứa scorer gốc và phần tổng hợp metric.
- `scripts/` là ba lệnh train, predict và benchmark.
- `notebooks/` dùng các module trên để khảo sát và chạy thí nghiệm.
- `configs/` chứa cấu hình, `data/splits/` chứa danh sách id dùng chung.
- `results/` lưu bảng điểm và hình minh họa đã kiểm chứng.
- `docs/` chứa phân công, ghi chép thí nghiệm và báo cáo.
- `app.py` là demo Streamlit, `samples/` chứa 15 ảnh mẫu cho demo.

## Cài đặt

Dùng Python 3.12. Tạo môi trường ảo rồi cài dependency.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Với GPU NVIDIA, cài cặp PyTorch 2.9 và torchvision 0.24 hỗ trợ CUDA theo bộ cài PyTorch phù hợp. CPU chạy được với `--device cpu`. Lần train pretrained đầu tiên cần tải trọng số ImageNet.

## Dữ liệu và checkpoint

Chạy các lệnh bên dưới từ thư mục project này. Mặc định `data_dir: ..` sử dụng bộ ảnh đang nằm cạnh project. Đổi `data_dir` trong YAML hoặc thêm `--data-dir DUONG_DAN_DU_LIEU` khi clone sang máy khác. Mọi đường dẫn trong YAML được tính từ gốc project. Đường dẫn truyền qua CLI được tính từ thư mục đang chạy.

Bộ chia có 7.032 train, 878 validation và 878 test nội bộ. Danh sách id được giữ đúng seed 0 từ notebook cũ. Chi tiết bố trí ảnh ở [data/README.md](data/README.md).

Checkpoint được lưu cục bộ trong `outputs/checkpoints/`. Có thể sao chép checkpoint CNN hiện có vào đó hoặc truyền trực tiếp bằng `--checkpoint`. Các lệnh dưới đây minh họa vị trí checkpoint cũ trong workspace hiện tại.

## Chạy inference và đánh giá CNN

Cấu hình cuối là ConvNeXt-Tiny + heatmap + Sobel, augmentation mạnh khi train và TTA ba tỉ lệ khi dự đoán.

```powershell
python scripts/predict.py --config configs/cnn_final.yaml --checkpoint ../ket_qua/convnext_sobel_heatmap.pt --evaluate test
python scripts/predict.py --config configs/cnn_final.yaml --checkpoint ../ket_qua/convnext_sobel_heatmap.pt
```

Lệnh đầu chấm 878 ảnh test nội bộ và lưu điểm theo bộ phận, ground truth, dự đoán trong `outputs/metrics/`. Lệnh sau tạo `outputs/submission_public_test.zip` và `outputs/submission_private_test.zip`, mỗi ZIP chứa `submission.csv`. Tùy dữ liệu hiện có, đặt `test_splits` trong YAML thành `[public_test]` hoặc cả hai tập. Public/private chính thức thiếu nhãn nên bước này chỉ xuất dự đoán.

TTA hỗ trợ `none`, `flip` và `multiscale` với heatmap. Baseline hồi quy dùng một lượt dự đoán. CNN dùng crop 160 × 160 để tương thích checkpoint hiện có.

## Demo Streamlit

Nhánh `demo-streamlit` đã kèm hai checkpoint CNN trong `outputs/checkpoints/`. Sau khi cài thư viện, bạn có thể chạy ngay trên ảnh mẫu hoặc ảnh tải lên.

| Mô hình | Checkpoint | Số lượt dự đoán hỗ trợ |
|---|---|---|
| CNN + Heatmap | `plain_cnn_heatmap.pt` | 1, 2 hoặc 6 |
| CNN + Tọa độ | `plain_cnn_regression.pt` | 1 hoặc 2 |

Để thử thêm mô hình, chép file `.pt` vào `outputs/checkpoints/` hoặc đặt `checkpoints_CNN_6_models.zip` trong thư mục đó hay thư mục Downloads. App ưu tiên file `.pt` trong `outputs/checkpoints/` nếu trùng tên với file trong ZIP.

Để đối chiếu với slide, chọn **Bộ dữ liệu có GT** → **test** → **c10308**, chọn **Không: chạy 1 lần** và bấm **Chạy model**. Mở **So sánh model** → **Chạy so sánh** để xem cả hai CNN trên cùng vùng cắt. Nếu chọn TTA mà một mô hình không hỗ trợ, cột **Số lượt** hiển thị 1 cho mô hình đó.

```powershell
python -m streamlit run app.py
```

Chọn model, chọn ảnh mẫu hoặc tải ảnh lên, kiểm tra khung rồi bấm **Chạy model**. App hiển thị 15 điểm, các bước crop, heatmap, TTA và so sánh giữa các model. Khi có `train.csv` và ảnh gốc, app chấm thêm sai số so với ground truth.

Nút **Tự tìm chim** dùng Faster R-CNN đã huấn luyện trên COCO của torchvision, không phải model của nhóm. Lần đầu cần mạng để tải khoảng 75 MB.

Ảnh trong `samples/` lấy từ [imagenet-sample-images](https://github.com/EliSchwartz/imagenet-sample-images), bản quyền thuộc người chụp. Thay hoặc bỏ thư mục này trước khi công khai repo.

## Train từ đầu và fine-tune

```powershell
python scripts/train_cnn.py --config configs/cnn_baseline.yaml
python scripts/train_cnn.py --config configs/cnn_reference.yaml
python scripts/train_cnn.py --config configs/cnn_final.yaml
```

Baseline dùng ResNet-18 hồi quy 15 epoch. Reference dùng ConvNeXt-Tiny heatmap 16 epoch. Cấu hình cuối fine-tune 5 epoch từ checkpoint reference. Tất cả chọn checkpoint theo validation, lưu loss và metric theo epoch. Dùng `--force` khi chủ động thay thế kết quả train cùng tên.

Nếu đã có checkpoint reference cũ, dùng lệnh sau.

```powershell
python scripts/train_cnn.py --config configs/cnn_final.yaml --init-checkpoint ../ket_qua/convnext_tiny_heatmap.pt
```

Kiểm tra nhanh vòng train bằng 128 ảnh train và 32 validation.

```powershell
python scripts/train_cnn.py --config configs/cnn_baseline.yaml --smoke
python scripts/train_cnn.py --config configs/cnn_final.yaml --init-checkpoint ../ket_qua/convnext_tiny_heatmap.pt --smoke
```

Smoke test lưu riêng trong `outputs/smoke/` và dùng một epoch. Điểm của lượt này chỉ phục vụ kiểm tra vận hành.

<a id="tv3-parts"></a>

## Benchmark ML truyền thống

```powershell
python scripts/benchmark_classical.py --config configs/classical.yaml
```

Bốn mô hình dùng HOG, màu Lab và PCA học từ train, với hai phiên bản có/không augmentation. Mỗi phiên bản được chấm có/không TTA. Chọn cấu hình theo validation trước khi chấm test nội bộ. Kết quả nằm trong `outputs/metrics/classical_benchmark.csv`, cấu hình được chọn nằm trong `classical_selection.json`.

Nếu dữ liệu nằm trong repo ở `data/raw/`, thêm `--data-dir data/raw`. Tùy chọn `--smoke` chạy trên tập con nhỏ và lưu riêng vào `outputs/smoke/`. ML truyền thống dùng crop 128 × 128 như notebook nguồn.

Benchmark xuất thêm `outputs/metrics/classical_test_parts.csv` cho cấu hình thắng validation. Mỗi dòng ghi PCK, số nhãn nhìn thấy, số đúng, số sai và trung vị sai số chia cho cạnh dài nhất của bbox. Hai cột `gained_vs_single` và `lost_vs_single` đếm các điểm chuyển từ sai sang đúng và từ đúng sang sai so với cùng mô hình dự đoán một lượt. Nếu cấu hình được chọn tắt TTA, cả hai cột bằng 0. Tệp `classical_tta_parts.csv` luôn ghi kết quả bật TTA của cùng mô hình và chế độ huấn luyện để đối chiếu. Xem [phân tích TV3](docs/report.md#phương-pháp-ml-truyền-thống).

## Kiểm tra và notebook

```powershell
python -m unittest discover -s tests -v
python src/evaluation/scorer.py --selftest
```

Mở các notebook trong `notebooks/` bằng kernel của môi trường đã cài. Notebook tìm gốc project từ thư mục hiện tại. Mặc định notebook CNN kiểm tra train trên tập nhỏ rồi đánh giá checkpoint chỉ định, notebook ML chạy benchmark đầy đủ.

Bảng điểm và phạm vi kiểm chứng ở [docs/experiment_log.md](docs/experiment_log.md). Phân công và nguồn code ở [docs/contributions.md](docs/contributions.md). README, cấu hình và module tạo thành baseline chung để nhóm tiếp tục phát triển qua issue và PR.

## Chuẩn bị GitHub

Thư mục project này là gốc repository. Ngoài hai checkpoint CNN đã được theo dõi trên nhánh demo, `.gitignore` bỏ qua các kết quả mới, checkpoint khác, dữ liệu raw, cache và môi trường ảo. Ghi tên, tài khoản và link PR thực tế vào bảng contribution khi từng người hoàn thành công việc.

Code được tách từ notebook mẫu và các thí nghiệm có hỗ trợ AI. Nhóm cần kiểm chứng, nắm được phần mình phụ trách và ghi nhận mức hỗ trợ theo quy định môn học. Trọng số khởi tạo lấy từ torchvision, scorer kế thừa bản cung cấp trong đề.
