## 1. Tools used

- Codex hỗ trợ soạn bộ quy tắc chung cho dự án.

## 2. Main purposes

- Thống nhất cách viết code, xử lý dữ liệu, kiểm chứng và phối hợp với AI theo hướng gọn, dễ hiểu.

## 3. Student contributions

- Người dùng chốt mục tiêu bài tập môn học, ngôn ngữ, mức tự chủ của AI, hướng baseline và cung cấp liên kết nguồn dữ liệu Kaggle.

## 4. Important AI-generated components

- Soạn [quy tắc dự án](agents/AGENTS.md) và thêm liên kết quy tắc vào README.

## 5. Prompt purpose

- Lập bộ quy tắc áp dụng cho cả nhóm, không bắt buộc dùng skill Ponytail; triển khai sau khi người dùng chốt kế hoạch.

## 6. Student modifications

- Chưa ghi nhận chỉnh sửa trực tiếp của thành viên đối với các tài liệu quy tắc trong lần triển khai này.

## 8. Validation method

- Kiểm tra diff và liên kết nội bộ của các tài liệu đã sửa; không chạy huấn luyện vì lần này chỉ thay đổi tài liệu.
- Chưa đối chiếu CSV với bản trên Kaggle hoặc xác minh giấy phép dữ liệu.

## Rà soát thư mục agents

- Người dùng thêm thư viện rule/skill và yêu cầu kiểm tra tính phù hợp, chuyển rule chung vào đó.
- Ban đầu AI phân loại và giữ rule nhập sẵn làm tham khảo. Sau đó người dùng yêu cầu xóa phần không cần và gộp cho gọn.
- AI gộp quy tắc vào `agents/AGENTS.md`, xóa thư viện rule/template/skill không dùng, chỉ mục dư và `AGENTS.md` ở gốc theo yêu cầu người dùng.
- Kiểm chứng: kiểm tra liên kết nội bộ, cấu trúc còn lại và diff. Không chạy mô hình vì chỉ dọn tài liệu.

## Sửa sai phạm vi dọn rule

- AI đã hiểu sai và xóa cả thư viện thay vì chỉ xử lý phần không phù hợp. Người dùng yêu cầu khôi phục.
- Khôi phục 9 rule và 11 template từ `D:\Download\agentskill\agents`; đối chiếu SHA-256 đủ 20 file với bản nguồn.
- Giữ bộ quy tắc riêng ở `agents/AGENTS.md`, thêm chỉ mục nêu phần dùng được và những ngoại lệ cụ thể; không tiếp tục xóa tài liệu chung.
- Chưa khôi phục thư mục `skills/`: chưa tìm thấy bản sao đầy đủ. Không ghi nhận là đã khôi phục toàn bộ thư mục agents.

## Chọn lọc rule theo phạm vi bài tập

- Theo yêu cầu người dùng, bỏ riêng rule PyTorch, rule checkpoint huấn luyện dài và mẫu báo cáo HTML; giữ 7 rule chung và 10 template.
- Chỉnh các rule chung, mẫu cấu trúc và checklist kiểm tra nhanh cho bài phân loại email spam; bỏ các điều khoản ép notebook/src, GPU, metadata và quy trình nặng không cần thiết.
- Bộ quy tắc đã thống nhất vẫn nằm ở `agents/AGENTS.md`. Bản gốc rule/template còn ở `D:\Download\agentskill\agents`.
- Kiểm chứng: kiểm tra diff, liên kết của rule đang áp dụng và số file còn lại; không chạy mô hình vì chỉ sửa tài liệu.

## Hoàn thiện rule và template

- Người dùng đã thêm lại thư mục skills và yêu cầu chỉ xóa phần không phù hợp, đồng thời kiểm tra tính đầy đủ của bộ rule.
- AI xóa đúng 13 skill đã rà soát: 12 skill thiết kế giao diện/ảnh và full-output-enforcement. Giữ 7 rule chung và 10 template.
- Chỉnh 8 template còn lệch sang tiếng Việt, ví dụ text/TF-IDF, thông tin chưa đo và nhật ký tùy chọn; bỏ tên người, đường dẫn dự án khác, số liệu minh họa và yêu cầu quy trình thừa.
- Bổ sung rule bảo vệ thông tin nhạy cảm, xử lý nhất quán khi dự đoán, lựa chọn tham số không dùng test cuối, cách ghi phụ thuộc/môi trường và cách báo khi không kiểm chứng được.
- Kiểm chứng: đọc lại nội dung, kiểm tra diff, toàn bộ liên kết nội bộ trong agents và các điểm vào README/AI_USAGE; xác nhận còn 7 rule, 10 template. Không chạy mô hình vì chỉ thay đổi tài liệu.
