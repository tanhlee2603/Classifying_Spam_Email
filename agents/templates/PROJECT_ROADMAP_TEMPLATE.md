# Kế hoạch: <tên dự án>

Mẫu tùy chọn theo [quy tắc dự án](../AGENTS.md). Dùng một bảng ngắn khi nhóm cần phân công và theo dõi, không tạo thêm báo cáo tiến độ trùng nội dung.

- Mục tiêu: <kết quả cần đạt theo đề bài>
- Ràng buộc đã biết: <hạn nộp, môi trường hoặc yêu cầu thật; chưa biết thì ghi chưa chốt>

| Phần việc | Điều kiện hoàn thành | Phụ thuộc | Người phụ trách | Thời hạn | Trạng thái |
| --- | --- | --- | --- | --- | --- |
| Kiểm tra dữ liệu | Có kết quả kiểm tra nhãn, thiếu và trùng | CSV | <chưa phân công> | <chưa chốt> | <cập nhật thực tế> |
| Baseline | TF-IDF + Naive Bayes chạy lại được, không rò rỉ dữ liệu | Dữ liệu đã kiểm tra | <chưa phân công> | <chưa chốt> | <cập nhật thực tế> |
| Đánh giá | Đủ metric và confusion matrix theo rule | Baseline | <chưa phân công> | <chưa chốt> | <cập nhật thực tế> |
| Dự đoán email mới | Dùng lại tiền xử lý và vectorizer đã fit | Baseline | <chưa phân công> | <chưa chốt> | <cập nhật thực tế> |
| Tài liệu | Có cách chạy, kết quả, giới hạn và nhật ký AI | Kết quả đã kiểm chứng | <chưa phân công> | <chưa chốt> | <cập nhật thực tế> |

- Vướng mắc chính: <nếu có>
- Bước tiếp theo: <việc gần nhất>
