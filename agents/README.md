# Quy tắc dự án

[AGENTS.md](AGENTS.md) là bộ quy tắc mới đã thống nhất cho cả nhóm và AI, được ưu tiên nếu tài liệu khác có mâu thuẫn.

## Rule chung được giữ

Các rule này đã được chỉnh cho bài phân loại spam:

- [Cách AI làm việc](rules/AGENT_AI.md).
- [Kiểm tra trước khi sửa](rules/CODEBASE_AUDIT.md).
- [Quy tắc commit](rules/COMMIT_CONVENTION.md).
- [Markdown](rules/MD_CONVENTION.md).
- [Đặt tên](rules/NAMING_CONVENTION.md).
- [Notebook](rules/NOTEBOOK_HEADER_CONVENTION.md).
- [Báo cáo kết quả](rules/RESULTS_REPORTING.md).

Giữ nguyên tắc đọc trước, sửa gọn, kiểm chứng, bảo vệ dữ liệu và báo trung thực. Bỏ các yêu cầu ép script/src, cấm train notebook, audit toàn repo, header 7 trường và báo cáo riêng cho mọi commit.

## Template

Giữ 10 template đã chỉnh theo bài phân loại spam. Chỉ dùng khi có nhu cầu, không bắt buộc tạo mọi tài liệu hoặc yêu cầu thành viên duyệt từng mục nhật ký.

| Khi cần | Template |
| --- | --- |
| Kiểm tra luồng dữ liệu và mô hình | [Kiểm tra nhanh](templates/SMOKE_TEST_CHECKLIST.md) |
| Xem cách tổ chức file | [Gợi ý cấu trúc](templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md) |
| Ghi lỗi cần tái hiện hoặc bàn giao | [Báo lỗi](templates/BUG_TEMPLATE.md) |
| Báo cáo một lần audit được yêu cầu | [Audit](templates/CODEBASE_AUDIT_TEMPLATE.md) |
| Ghi lý do quyết định quan trọng | [Quyết định](templates/DECISION_LOG_TEMPLATE.md) |
| So sánh thay đổi đã được chốt | [Thí nghiệm](templates/EXPERIMENT_TEMPLATE.md) |
| Mô tả công đoạn cần giải thích riêng | [Công đoạn](templates/PHASE_DOC_TEMPLATE.md) |
| Bàn giao phần việc đang làm | [Tiến độ](templates/PROGRESS_STATUS_TEMPLATE.md) |
| Lập kế hoạch và phân công | [Roadmap](templates/PROJECT_ROADMAP_TEMPLATE.md) |
| Ghi nguồn hoặc kiến thức cần tra lại | [Tham chiếu](templates/REFERENCE_TEMPLATE.md) |

Không ghi trùng cùng thông tin vào roadmap, progress và nhật ký AI. Đầu ra của template là tài liệu hoặc nội dung trong tài liệu liên quan, không đặt kết quả thực nghiệm vào thư mục quy tắc này. Thay phần đánh dấu chỗ trống bằng thông tin thực tế; phần chưa biết ghi rõ chưa biết.

## Đã loại khỏi phạm vi hiện tại

- Rule PyTorch/GPU/AMP: baseline không dùng deep learning.
- Rule checkpoint huấn luyện dài: không cần optimizer/scheduler/RNG state, TensorBoard hay run registry.
- Mẫu báo cáo HTML điều hành: không thuộc yêu cầu bài tập.
- 12 skill UI/frontend/branding/tạo ảnh/Stitch: không phục vụ baseline ML hiện tại.
- Skill full-output-enforcement: yêu cầu xuất dài và dừng chờ người dùng không phù hợp; nguyên tắc làm đầy đủ và báo trung thực đã có trong rule chung.

Không cần thư mục skills cho phạm vi hiện tại. Không tự thêm website, API, GPU hoặc công cụ mới chỉ để sử dụng một skill.
