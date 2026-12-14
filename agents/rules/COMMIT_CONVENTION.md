# Quy tắc commit

Tuân theo [quy tắc chung](../AGENTS.md). AI chỉ commit khi người dùng cho phép.

- Mỗi commit thể hiện một thay đổi hợp lý; kèm tài liệu hoặc kiểm tra cần thiết cho chính thay đổi đó.
- Dùng dạng `type: mô tả ngắn` hoặc `type(scope): mô tả ngắn`.
- Type thường dùng: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`.
- Chỉ stage file thuộc công việc; không đưa secret, môi trường ảo hoặc artifact không cần thiết vào commit.
- Kiểm tra diff và kết quả xác minh trước khi commit.
- Không bắt buộc Companion-Doc, báo cáo riêng cho từng commit, merge --no-ff hoặc tag.
