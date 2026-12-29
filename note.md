# Đây là ghi chú cho nhóm.

1. Tách ipynb ra thành scripts và md

	viết từng heading thành các .py rồi gọi vào ipynb

2. Làm split trước khi preprocess để tránh leakage data
data preparation pipelin
Data collection -> Split -> eda -> preprocessing -> feature engineering

3. Cuối EDA phải có kết luận hướng đi (chose method) đề xuất feature

## Các thành phần chưa hoàn thành / còn thiếu (từ [Define_Problem.md](docs/Project/Define_Problem.md))

- **Target users (người dùng cuối):** Chưa xác định rõ đối tượng sử dụng thực tế và kịch bản tích hợp ngoài phạm vi đồ án nhóm ([Define_Problem.md — Target users](docs/Project/Define_Problem.md#target-users)).
- **Ngưỡng đánh giá mục tiêu (Evaluation criteria):** Chưa có ngưỡng F1 / Precision / Recall cụ thể; cần cập nhật sau khi chạy baseline ([Define_Problem.md — Evaluation criteria](docs/Project/Define_Problem.md#evaluation-criteria), [PIPELINE.md](docs/PIPELINE.md)).
- **Tài liệu dự án còn bỏ trống:** Các mục trong [Classifying_Spam_Email.md](Classifying_Spam_Email.md) và các mục 2, 3, 7, 9, 10 trong [README.md](README.md) chưa được điền nội dung.
- **Preprocessing & Feature Extraction (TV4):** Chưa triển khai tiền xử lý văn bản, TF-IDF và các đặc trưng đề xuất từ [EDA.md](docs/EDA.md) ([Define_Problem.md — Core feature](docs/Project/Define_Problem.md#core-feature)).
- **Huấn luyện, Tuning, Ensemble & Dự đoán mới:** Chưa có kết quả baseline (`MultinomialNB`, `LogisticRegression`, `LinearSVC`), đánh giá trên `validation`/`test`, lưu mô hình `joblib` và luồng dự đoán email mới ([PIPELINE.md](docs/PIPELINE.md)).
- **Timeline sau giai đoạn Collect:** Chưa chốt lịch chi tiết cho các bước sau hạn collect trong [TIMELINE.md](docs/TIMELINE.md) và [README.md](README.md).
