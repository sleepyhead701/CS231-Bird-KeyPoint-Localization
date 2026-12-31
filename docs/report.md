# Đồ án định vị 15 bộ phận của chim

## Bài toán và dữ liệu

Đầu vào gồm ảnh một con chim và bounding box. Đầu ra là 15 cặp tọa độ theo ảnh gốc. Chấm PCK@0,05 với ngưỡng 5% cạnh dài hơn của bbox, chỉ tính các điểm nhìn thấy.

Nhóm tách 8.788 ảnh có nhãn thành 7.032 ảnh huấn luyện, 878 ảnh xác thực và 878 ảnh kiểm tra nội bộ. Tập Test của đề gồm 3.000 ảnh chưa có nhãn để tự chấm. Trên phần huấn luyện, 84.360/105.480 mốc nhìn thấy được. Mỗi ảnh có từ 4 đến 15 mốc hợp lệ. Các mốc bị khuất vẫn có đầu ra nhưng không tham gia hàm mất mát và PCK.

## Phương pháp CNN

Từ khung bao, lấy vùng vuông cùng tâm với cạnh bằng 1,3 lần cạnh dài của khung rồi đưa về 160 × 160. Mỗi khối CNN dùng hai lớp tích chập 3 × 3 kèm BatchNorm, ReLU và một lớp gộp cực đại. Khối đầu có bước 2 ở lớp tích chập thứ nhất. Khi lật ngang, nhóm hoán đổi mắt, chân và cánh trái/phải cùng cờ nhìn thấy.

```text
Ảnh RGB → 40×40×32 → 20×20×64 → 10×10×128 → 5×5×256
  Tọa độ     Khối cuối → GAP → 256 → 30 số → 15 cặp (x, y)
  Heatmap    Bốn khối → chiếu về 64 kênh → nội suy và cộng → 15 lưới 40×40
```

- CNN tọa độ dùng sai số tuyệt đối L1 trên hai trục. CNN heatmap học phân bố Gaussian có độ lệch chuẩn 1,35 ô bằng entropy chéo. Khi suy luận, lấy trung bình tọa độ theo xác suất trong cửa sổ 5 × 5 quanh đỉnh rồi đổi về ảnh gốc.
- ResNet-18 thay bốn khối CNN bằng bộ trích đặc trưng khởi tạo từ ImageNet và giữ cách tạo heatmap. Tốc độ học cực đại của bộ trích là 0,0008 với ResNet-18 và 0,0015 với CNN. Đầu dự đoán dùng 0,0015.
- Cả ba dùng AdamW, OneCycleLR, 14 epoch, tối đa 64 ảnh mỗi lô. Chọn trọng số theo PCK xác thực hai lượt. TTA sáu lượt dùng ba tỉ lệ 0,9, 1,0 và 1,1 với ảnh gốc và ảnh lật ở mỗi tỉ lệ. Đưa các bản đồ về cùng hệ tọa độ, đổi kênh và chuẩn hóa trước khi gộp.

| Mạng | Tham số | Epoch chọn | PCK xác thực khi lưu | PCK kiểm tra 1 lượt | PCK kiểm tra 6 lượt |
|---|---:|---:|---:|---:|---:|
| CNN tọa độ | 1.180.926 | 14 | 43,67% | 41,80% | — |
| CNN heatmap | 1.242.415 | 12 | 75,79% | 75,09% | 78,00% |
| ResNet-18 heatmap | 11.276.431 | 13 | 86,02% | 84,66% | 87,04% |

Ở một lượt, 3.964 mốc chỉ đúng với CNN heatmap và 441 mốc chỉ đúng với CNN tọa độ. Mức tăng ròng là 3.523 mốc. Với CNN heatmap, chuyển từ một lên sáu lượt sửa được 598 mốc nhưng làm sai 290 mốc. ResNet-18 sửa 416 mốc và làm sai 164 mốc ở cùng phép so sánh. Xem [lệnh tái lập](../README.md) và [nhật ký](experiment_log.md).

## Phương pháp ML truyền thống

### Đặc trưng và quy trình

Từ bbox, lấy vùng vuông cùng tâm có cạnh bằng 1,30 lần cạnh dài nhất rồi đưa về 128 × 128 pixel. HOG mô tả hướng biên trên ảnh xám bằng 9 khoảng góc, ô 16 × 16 và khối 2 × 2 ô. Ghép 1.764 giá trị HOG đã chuẩn hóa với 192 giá trị màu Lab trên lưới 8 × 8. PCA giảm 1.956 chiều xuống 160 chiều. Mỗi chế độ huấn luyện học PCA riêng trên tập train với seed 0.

Mô hình học tọa độ chuẩn hóa trong vùng cắt. Chỉ dùng nhãn nhìn thấy và còn trong khung sau biến đổi. Bốn phương pháp khác nhau ở cách suy ra tọa độ từ đặc trưng.

| Mô hình | Cách dự đoán |
|---|---|
| Ridge | Hồi quy tuyến tính hai tọa độ cho từng bộ phận với phạt L2, α = 0,5. |
| RBF–Nyström | Xấp xỉ kernel RBF bằng 768 thành phần rồi dùng Ridge với α = 0,2. Hệ số γ bằng nghịch đảo trung vị khoảng cách bình phương trên 2.048 cặp train lấy mẫu. |
| k-NN | Trong 96 láng giềng gần nhất, lấy tối đa 15 mẫu có nhãn cho từng bộ phận. Tính trung bình tọa độ với trọng số 1/(d² + 10⁻⁶). Nếu không có mẫu hợp lệ, dùng tọa độ trung bình của bộ phận đó trên train. |
| Extra Trees | Lấy trung bình dự đoán của 40 cây cho mỗi bộ phận. Độ sâu tối đa 24, mỗi lá có ít nhất 8 mẫu và mỗi lần chia xét 25% đặc trưng. |

Augmentation tạo ba phiên bản cho mỗi ảnh train gồm ảnh gốc, bản lật ngang và một biến thể ngẫu nhiên thay đổi tỉ lệ, góc, vị trí, hướng lật, tương phản và độ sáng. Tập huấn luyện tăng từ 7.032 lên 21.096 mẫu. TTA dùng ba tỉ lệ 0,9, 1,0 và 1,1, mỗi tỉ lệ có hai hướng lật. Trước khi lấy trung bình sáu dự đoán, chương trình đổi lại nhãn trái/phải của bản lật và đưa tọa độ về ảnh gốc.

### Kết quả PCK@0,05 của lần chạy ban đầu

Mỗi ô ghi **validation / test nội bộ** theo phần trăm, mỗi tập gồm 878 ảnh. Chọn cấu hình theo validation trước khi chấm test. Số liệu lấy từ [16 lượt so sánh](../results/metrics/classical_benchmark.csv) và [cấu hình được chọn](../results/metrics/classical_selection.json).

| Mô hình | Gốc | Chỉ TTA | Chỉ augmentation | Augmentation + TTA |
|---|---:|---:|---:|---:|
| Ridge | 13,568 / 12,773 | 13,558 / 12,896 | 12,994 / 12,688 | 13,329 / 12,933 |
| RBF–Nyström | 17,304 / 17,827 | 17,877 / 17,714 | 17,839 / 17,950 | 18,708 / 18,857 |
| k-NN | 19,597 / 19,150 | 19,167 / 18,621 | 21,412 / 21,946 | **21,699 / 21,625** |
| Extra Trees | 8,246 / 8,153 | 7,969 / 7,907 | 9,775 / 9,485 | 9,507 / 9,325 |

**k-NN với augmentation và TTA** đạt 21,6988% trên validation và 21,6249% trên test. Ở cả bốn chế độ, thứ tự theo validation đều là k-NN, RBF–Nyström, Ridge, Extra Trees. Khi cùng bật augmentation và TTA, k-NN hơn RBF–Nyström 2,768 điểm phần trăm trên test.

### Phân tích lỗi

- **Augmentation** giúp k-NN tăng từ 19,150% lên 21,946% trên test khi tắt TTA, tương ứng thêm 296 điểm đúng. Cùng điều kiện, RBF–Nyström và Extra Trees cũng tăng, còn Ridge giảm 0,085 điểm phần trăm. Tác động phụ thuộc mô hình.
- **TTA** trên k-NN đã tăng cường dữ liệu giúp validation tăng 0,287 điểm phần trăm nhưng làm test giảm 0,321 điểm phần trăm, từ 2.323 xuống 2.289 điểm đúng. Đây là chênh lệch ròng. Dữ liệu tổng hợp không cho biết cụ thể những điểm nào đổi từ đúng sang sai. Giữ lựa chọn ban đầu để tránh chọn lại theo test.
- **Sai số tổng thể** của cấu hình được chọn là 8.296 trên 10.585 điểm nhìn thấy (78,3751%). Số đếm suy ra từ PCK chưa làm tròn và [tổng nhãn nhìn thấy trên cùng tập test](../results/metrics/cnn_final.csv). CNN đạt 89,5890%, cao hơn 67,9641 điểm phần trăm. Các khác biệt về đặc trưng, dữ liệu tiền huấn luyện và cách dự đoán cùng ảnh hưởng đến so sánh này.

### Đánh giá theo 15 bộ phận trên dữ liệu phục dựng

Lần chạy ban đầu chỉ lưu PCK tổng hợp. Để đo lỗi từng bộ phận, nhóm dùng [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) và [phục dựng tập có nhãn](experiment_log.md#tv3--kiểm-chứng-trên-cub-200-2011) theo các manifest trong repo. Số nhãn nhìn thấy khớp ở cả 15 bộ phận. Ảnh, bước tiền xử lý và môi trường ban đầu chưa được xác minh là trùng khớp hoàn toàn.

Trong [16 cấu hình chạy lại](../results/metrics/cub_replay/classical_benchmark.csv), validation chọn **k-NN có augmentation, tắt TTA** với 20,7529%. Cấu hình này đạt 21,1620% trên test (2.240/10.585). Nếu giữ cấu hình cũ có TTA, điểm lần này là 20,3230% trên validation và 20,8597% trên test, thấp hơn kết quả test cũ 0,7652 điểm phần trăm. Bảng dưới chỉ mô tả lần chạy lại.

| Bộ phận | Nhìn thấy | Đúng | Sai | PCK một lượt (%) | PCK có TTA (%) | Số đúng tăng/giảm khi bật TTA |
|---|---:|---:|---:|---:|---:|---:|
| Lưng | 686 | 191 | 495 | 27,84 | 27,99 | +1 |
| Mỏ | 873 | 138 | 735 | 15,81 | 14,09 | -15 |
| Bụng | 772 | 206 | 566 | 26,68 | 25,13 | -12 |
| Ngực | 810 | 187 | 623 | 23,09 | 22,35 | -6 |
| Đỉnh đầu | 863 | 181 | 682 | 20,97 | 21,78 | +7 |
| Trán | 859 | 147 | 712 | 17,11 | 17,35 | +2 |
| Mắt trái | 437 | 131 | 306 | 29,98 | 30,21 | +1 |
| Chân trái | 650 | 116 | 534 | 17,85 | 18,46 | +4 |
| Cánh trái | 502 | 84 | 418 | 16,73 | 17,53 | +4 |
| Gáy | 847 | 197 | 650 | 23,26 | 22,90 | -3 |
| Mắt phải | 450 | 147 | 303 | 32,67 | 34,44 | +8 |
| Chân phải | 655 | 110 | 545 | 16,79 | 16,49 | -2 |
| Cánh phải | 489 | 95 | 394 | 19,43 | 19,84 | +2 |
| Đuôi | 825 | 119 | 706 | 14,42 | 13,70 | -6 |
| Họng | 867 | 191 | 676 | 22,03 | 20,07 | -17 |
| **Tổng** | **10.585** | **2.240** | **8.345** | **21,16** | **20,86** | **−32** |

Ba cột số đếm dùng [dự đoán một lượt](../results/metrics/cub_replay/classical_test_parts.csv). PCK tổng bằng tổng số đúng chia cho số nhãn nhìn thấy. [Đối chiếu từng điểm trước và sau TTA](../results/metrics/cub_replay/classical_tta_parts.csv) cho thấy ba đặc điểm.

- **Đuôi có tỉ lệ đúng thấp nhất** (14,42%), còn mỏ đóng góp nhiều điểm sai nhất (735). Mỏ, trán và đuôi chiếm 2.153/8.345 lỗi, khoảng 25,8%. Đây là ba vị trí đáng ưu tiên kiểm tra khi xem lại ảnh.
- **Mắt phải và mắt trái có PCK cao nhất** (32,67% và 29,98%). Mỗi mắt chỉ nhìn thấy trên khoảng một nửa số ảnh. Không thể suy ra mắt phải dễ định vị hơn mắt trái trên cùng tư thế chỉ từ hai tỉ lệ này.
- **TTA sửa đúng 439 điểm và làm sai 471 điểm**. Mắt phải tăng ròng 8 điểm, trong khi họng và mỏ lần lượt mất 17 và 15 điểm. Một giả thuyết là khi các láng giềng có tư thế khác nhau, trung bình tọa độ làm lệch các điểm ở xa tâm như mỏ và đuôi. Cần xem các láng giềng của từng ảnh để kiểm chứng nguyên nhân này.

## Giới hạn đánh giá

Các điểm số hiện có là kết quả trên một bộ chia đã dùng nhiều lần trong khảo sát. Augmentation, độ phân giải và pretrained khác nhau giữa các pipeline cần được ghi rõ khi so sánh. Điểm test nội bộ dùng để báo cáo sau bước chọn cấu hình theo validation.
