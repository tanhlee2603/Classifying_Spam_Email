# Thí nghiệm: <mục tiêu>

Mẫu tùy chọn theo [quy tắc báo cáo](../rules/RESULTS_REPORTING.md). Không tự mở rộng mô hình hoặc tuning ngoài phạm vi đã chốt.

- Câu hỏi: <điều muốn kiểm tra>
- Baseline: <TF-IDF + Naive Bayes hoặc baseline thực sự có>
- Thay đổi: <ví dụ tham số TF-IDF; chỉ khi đã được chốt>
- Giữ nguyên: <dữ liệu, split, seed và các thiết lập khác>
- Thiết lập: <tỷ lệ chia, seed, tham số vectorizer và mô hình thực tế>
- Chống rò rỉ: <xử lý trùng, fit TF-IDF trên train, cách chọn tham số không dùng test cuối>

| Cấu hình | Tập đánh giá | Accuracy | Precision spam | Recall spam | F1 spam |
| --- | --- | --- | --- | --- | --- |
| <cấu hình thực tế> | <validation/test> | <chưa đo> | <chưa đo> | <chưa đo> | <chưa đo> |

- Confusion matrix: <kết quả hoặc vị trí xem, thứ tự nhãn>
- Cách chạy lại: <lệnh thực tế hoặc các cell cần chạy từ kernel sạch>
- Kết luận: <dựa trên kết quả thực sự có>
- Giới hạn: <lỗi, đánh đổi hoặc phần chưa kiểm chứng>

Không dùng số liệu minh họa làm kết quả. Khi cần chọn tham số, dùng validation hoặc cross-validation trên phần huấn luyện; không chọn dựa trên test cuối cùng.
