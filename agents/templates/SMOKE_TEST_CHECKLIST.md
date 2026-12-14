# Kiểm tra nhanh luồng phân loại spam

Mẫu dùng khi thay đổi xử lý hoặc mô hình; tuân theo [quy tắc dự án](../AGENTS.md).

- [ ] Đọc được CSV từ thư mục gốc, có cột text và spam.
- [ ] Kiểm tra dữ liệu thiếu, nhãn hợp lệ và nội dung trùng; không sửa CSV gốc.
- [ ] Không có cùng nội dung ở cả tập huấn luyện và kiểm thử.
- [ ] Chỉ fit TF-IDF trên tập huấn luyện; transform dữ liệu kiểm thử không lỗi.
- [ ] Dự đoán có số phần tử đúng và chỉ chứa nhãn hợp lệ.
- [ ] Sinh được các metric và confusion matrix với thứ tự nhãn rõ.
- [ ] Chạy lại luồng chính từ đầu với cùng seed; ghi lệnh hoặc cách chạy và kết quả thực tế.

Không cần GPU, epoch, checkpoint hoặc CLI riêng cho kiểm tra này. Sửa tài liệu đơn thuần chỉ cần kiểm tra diff và liên kết.
