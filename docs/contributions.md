# Phân công và đóng góp

## Phạm vi của từng phần

| Phần việc | Mã nguồn và tài liệu |
|---|---|
| CNN, ResNet-18, huấn luyện, TTA và đối chiếu kết quả | [Kiến trúc](../src/cnn/models.py), [huấn luyện](../src/cnn/train.py), [suy luận](../src/cnn/predict.py), [so sánh hai đầu ra](../scripts/compare_plain_heads.py), [so sánh hai mạng](../scripts/compare_plain_resnet.py) |
| Dữ liệu, tăng cường, minh họa và demo | [Khảo sát](../notebooks/01_data_exploration.ipynb), [đọc và biến đổi ảnh](../src/data/), [trực quan hóa](../src/visualization.py), [Streamlit](../app.py) |
| Học máy truyền thống, chấm điểm và phân tích lỗi | [Đặc trưng và mô hình](../src/classical/), [đánh giá](../src/evaluation/), [kiểm thử](../tests/test_classical.py), [bảng điểm CUB phục dựng](../results/metrics/cub_replay/), [nhật ký](experiment_log.md#tv3--kiểm-chứng-trên-cub-200-2011) |

## Một số commit của nhóm

Các tên dưới đây là tên tác giả trong lịch sử Git. Liên kết dẫn thẳng tới thay đổi tương ứng.

| Tác giả Git | Thay đổi |
|---|---|
| sleepyhead701 | [Hai kiến trúc đầu ra của CNN](https://github.com/sleepyhead701/bird-keypoint-localization/commit/6aa0b747b0d01c1c2dc4696c6b769a6e79ba7dd6) và [tích hợp cả hai vào demo](https://github.com/sleepyhead701/bird-keypoint-localization/commit/2138779e5c44b1a17f1c5f228908fb964bcd9ddb) |
| anhphan-magnitudeminds | [Xây dựng ứng dụng Streamlit và chuẩn bị ảnh mẫu](https://github.com/sleepyhead701/bird-keypoint-localization/commit/7aaff4a3ee3819798c6f9f1a7a5f59d163132046) |
| FreddyNguyen-UIT | [Xuất và kiểm thử sai số theo bộ phận](https://github.com/sleepyhead701/bird-keypoint-localization/commit/bab9ac8cd43955c822bf743e86b0ed40adb453c0) và [phân tích TTA trên dữ liệu phục dựng](https://github.com/sleepyhead701/bird-keypoint-localization/commit/75541985f6027b891915af708832a3963cb69dfe) |

## Nguồn mã

Mã được phát triển từ `notebook_mau.ipynb`, `notebook_mau_mtd.ipynb`, `benchmark_ml_truyen_thong.ipynb` và chương trình chấm `scorer.py` của đề. Nhóm sử dụng torchvision cho ResNet-18 và trọng số ImageNet. Việc tách module, bổ sung thí nghiệm và kiểm thử có sự hỗ trợ của Codex, bao gồm phần kiểm chứng ML truyền thống.
