# Rà soát: <phạm vi>

Mẫu dùng khi có yêu cầu audit, theo [quy tắc kiểm tra](../rules/CODEBASE_AUDIT.md). Không bắt buộc cho mọi thay đổi.

- Phiên bản hoặc trạng thái Git: <thông tin đã kiểm tra>
- Phạm vi: <file, notebook hoặc luồng đã đọc>
- Cách kiểm tra: <đọc code, lệnh hoặc kiểm thử thực sự đã chạy>

| Vấn đề | Mức ảnh hưởng | Vị trí | Bằng chứng | Cách xử lý | Trạng thái |
| --- | --- | --- | --- | --- | --- |
| <mô tả cụ thể> | <cao / vừa / thấp> | <file/cell> | <kết quả quan sát> | <đề xuất> | <chưa sửa / sửa một phần / đã xác minh> |

Ưu tiên tính đúng, rò rỉ dữ liệu, khả năng chạy lại và an toàn dữ liệu. Code cần dễ hiểu cho các thành viên; đánh giá hình thức theo ảnh hưởng thực tế, không mặc định AI là người đọc chính.

- Việc cần làm trước: <nếu có>
- Chưa kiểm tra: <phạm vi và giới hạn>
