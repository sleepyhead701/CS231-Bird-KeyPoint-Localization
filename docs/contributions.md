# Phân công và ghi nhận đóng góp

Project này được tách từ ba notebook trong workspace với hỗ trợ AI. Các module hiện tại là baseline chung cho nhóm tiếp tục hoàn thiện và kiểm chứng. Bảng dưới là phân công đề xuất, cập nhật tên và bằng chứng thực tế khi thực hiện.

| Thành viên | Phạm vi chính | GitHub | PR / bằng chứng đã hoàn thành |
|---|---|---|---|
| TV1 — Bạn | `src/cnn/`, tích hợp CLI, checkpoint, TTA, phần mô hình trong báo cáo | Điền tài khoản | Điền sau khi thực hiện |
| TV2 | `src/data/`, `src/visualization.py`, khảo sát dữ liệu, kiểm tra tọa độ | Điền tài khoản | Điền sau khi thực hiện |
| TV3 | `src/classical/`, `src/evaluation/`, benchmark, phân tích lỗi | Chưa xác nhận tài khoản | [Báo cáo](report.md#phương-pháp-ml-truyền-thống), [bảng điểm](../results/metrics/cub_replay/), [kiểm thử](../tests/test_classical.py), [nhật ký](experiment_log.md#tv3--kiểm-chứng-trên-cub-200-2011) |

Mỗi người nhận issue, tạo branch, commit thay đổi mình thực hiện và mở PR. Review chéo theo vòng TV1 → TV2 → TV3 → TV1. Link PR và log kiểm chứng là bằng chứng contribution.

Nguồn ban đầu gồm `notebook_mau.ipynb`, `notebook_mau_mtd.ipynb`, `benchmark_ml_truyen_thong.ipynb` và `scorer.py` được cung cấp trong workspace. Mô hình kế thừa torchvision và dùng pretrained ImageNet khi cấu hình yêu cầu.

Phần bổ sung cho phạm vi TV3 có hỗ trợ của Codex. Các liên kết ghi nhận sản phẩm kỹ thuật. Danh tính người thực hiện, PR và review chéo cần được xác nhận riêng.
