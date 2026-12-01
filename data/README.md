# Dữ liệu

`data/splits/` chứa manifest id đã cố định. Giữ nguyên thứ tự dòng để các thí nghiệm dùng đúng dữ liệu và seed trước đây.

Thư mục được trỏ tới bởi `data_dir` cần có cấu trúc sau.

```text
DATA_DIR/
├── train.csv
├── train/{id}.jpg
├── public_test.csv
├── public_test/{id}.jpg
└── private_test/
    ├── private_test.csv
    └── private_test/{id}.jpg
```

Private test cũng hỗ trợ `DATA_DIR/private_test.csv` cùng `DATA_DIR/private_test/{id}.jpg`. Hàm đọc tự nhận vị trí CSV và lớp thư mục ảnh lồng như bộ ảnh hiện có.

CSV train chứa id, kích thước ảnh, bbox, và ba trường x/y/visible cho mỗi bộ phận. CSV test chính thức chỉ có thông tin ảnh và bbox. Nhãn trái/phải theo cơ thể chim. Các nhãn khuất được bỏ khỏi loss và metric.

Ảnh dữ liệu nằm ngoài repository hoặc trong `data/raw/` đã được gitignore. Quyền chia sẻ bộ ảnh theo nguồn cung cấp và yêu cầu giảng viên.
