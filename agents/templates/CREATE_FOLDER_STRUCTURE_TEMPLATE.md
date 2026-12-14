# Gợi ý cấu trúc dự án

Tuân theo [quy tắc chung](../AGENTS.md). Đây là gợi ý, không phải cây thư mục bắt buộc.

Cấu trúc hiện có đủ để bắt đầu:

- Notebook ở gốc để khám phá, xử lý, huấn luyện và đánh giá.
- dataset/ chứa CSV gốc; không ghi đè dữ liệu.
- doc/ chứa đề bài và tài liệu môn học.
- agents/ chứa quy tắc và template.
- README.md ghi cách chạy, kết quả và giới hạn.
- AI_USAGE.md ghi hỗ trợ đáng kể của AI.
- requirements.txt ghi phụ thuộc thực sự cần.

Chỉ thêm src/ khi cần tái sử dụng code hoặc chạy script; thêm tests/ khi có logic cần kiểm tra tự động. Chỉ tạo thư mục đầu ra khi có artifact cần lưu. Không dựng sẵn cấu trúc nhiều track, phase, configs hoặc experiments cho nhu cầu chưa có.
