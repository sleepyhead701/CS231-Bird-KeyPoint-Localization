# Đồ án định vị 15 bộ phận của chim

## Bài toán và dữ liệu

Đầu vào gồm ảnh một con chim và bounding box. Đầu ra là 15 cặp tọa độ theo ảnh gốc. Chấm PCK@0,05 với ngưỡng 5% cạnh dài hơn của bbox, chỉ tính các điểm nhìn thấy.

Dùng 7.032 ảnh train, 878 validation và 878 test nội bộ từ 8.788 ảnh có nhãn. Public/private chính thức dùng để xuất dự đoán. TV2 bổ sung thống kê, hình minh họa và phân tích dữ liệu.

## Phương pháp CNN

Backbone CNN kết hợp đặc trưng nhiều độ phân giải để tạo 15 heatmap. Gaussian target giữ tọa độ liên tục. Loss bỏ qua nhãn khuất. Sau giải mã, tọa độ được đổi ngược về ảnh gốc. Các cấu hình gồm ResNet-18, EfficientNet-B2 và ConvNeXt-Tiny, cùng nhánh Sobel ở cấu hình cuối.

TV1 bổ sung sơ đồ kiến trúc, lịch train, chi phí tính toán và phân tích augmentation/TTA.

## Phương pháp ML truyền thống

HOG, màu Lab theo ô và PCA tạo đặc trưng cho Ridge, RBF–Nyström, k-NN và Extra Trees. Học tọa độ theo từng bộ phận từ các nhãn nhìn thấy. So sánh ảnh gốc, augmentation, TTA và kết hợp augmentation với TTA.

TV3 bổ sung diễn giải các mô hình, bảng đánh giá và phân tích lỗi. Các kết quả đã chạy nằm trong `results/metrics/` và ghi chép thí nghiệm.

## Giới hạn đánh giá

Các điểm số hiện có là kết quả trên một bộ chia đã dùng nhiều lần trong khảo sát. Augmentation, độ phân giải và pretrained khác nhau giữa các pipeline cần được ghi rõ khi so sánh. Điểm test nội bộ dùng để báo cáo sau bước chọn cấu hình theo validation.
