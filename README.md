## 1. Project overview

Quy tắc làm việc cho thành viên và AI: [agents/AGENTS.md](agents/AGENTS.md).

## 2. Problem statement

## 3. Main features

## 4. System architecture

Xem [pipeline nhóm 7 người](docs/PIPELINE.md): collect → kiểm tra đầu vào → split 70/15/15 → EDA trên train → preprocessing/TF-IDF → phát triển mô hình (baseline NB/LR/SVM, Feature Engineering, tuning, ensemble) → chốt phương án bằng validation → test cuối. TV1 phụ trách collect đến EDA sau split; TV4 phụ trách preprocessing và đặc trưng.

Hạn collect: **hết thứ Năm 24/12/2026**, bắt đầu từ 22/12; lịch các bước sau chưa chốt. Xem [timeline nhóm](docs/TIMELINE.md).

Ba mô hình Multinomial Naive Bayes, Logistic Regression và SVM tuyến tính sẽ được tự cài đặt from scratch; vẫn dùng thư viện cho split, TF-IDF và metric. Xem [phạm vi triển khai](docs/PIPELINE.md#phạm-vi-from-scratch).

## 5. Folder structure

- [Notebook tổng](notebook/classifying_spam_email.ipynb): TV1 ở mục 1–5, preprocessing/features TV4 ở mục 6–7, LR from scratch và SVM từ main ở mục 8. NB/ensemble và mục 9–10 chưa hoàn thành.
- [src/data.py](src/data.py), [src/split.py](src/split.py), [src/eda.py](src/eda.py): kiểm tra/gộp nguồn, split và phân tích train.
- [src/preprocessing.py](src/preprocessing.py), [src/features.py](src/features.py): logic TV4, dùng lại trong notebook tổng và CLI.
- [Báo cáo EDA](docs/stages/EDA.md): nhận xét, bốn tiêu chí PDF và kết luận bàn giao TV4.
- [docs/stages](docs/stages/): báo cáo theo công đoạn — [chuẩn bị dữ liệu](docs/stages/DATA_PREPARATION.md), [EDA](docs/stages/EDA.md), [preprocessing](docs/stages/PREPROCESSING.md), [features](docs/stages/FEATURE_EXTRACTION.md). Notebook TV4 riêng đã gộp vào notebook tổng và được bỏ để tránh trùng.
- [reports/eda](reports/eda/): năm ảnh PNG, bảng thống kê và audit/checksum tái lập.
- [Theo dõi huấn luyện](docs/stages/TRAINING.md): module [src/training.py](src/training.py) dùng chung để ghi config/history/metric/log và đo thời gian dự đoán; kết quả thật sẽ nằm trong `reports/history/`.
- [tests](tests/): kiểm tra chuẩn bị dữ liệu, split và EDA.
- [Logistic Regression](docs/algorithm/LOGISTIC_REGRESSION.md): công thức, cách train/tuning, history và giới hạn. Code model trong `src/models/`; không dùng classifier hoặc optimizer có sẵn.
- [Linear SVM](docs/algorithm/SVM.md): code nhận từ main trong `src/svm.py`, runner dùng chung `src/final_svm.py`; ghi history/metric/timing cùng vị trí với LR.

## 6. Installation / Run / Test

Từ thư mục gốc, cài phụ thuộc bằng `python -m pip install -r requirements.txt`. Mở notebook trong môi trường Jupyter/VS Code hiện có, chọn đúng kernel rồi Restart Kernel → Run All. Notebook chạy được khi kernel bắt đầu ở root hoặc thư mục notebook/; không tải NLTK hoặc dữ liệu qua mạng.

Chạy kiểm tra: `python -m unittest discover -s tests -v`.

Chạy riêng toàn bộ thực nghiệm LR: `python -X utf8 -m src.run_logistic_regression`. Chỉ dùng train/validation; mỗi lần chạy tạo thư mục mới trong `reports/history/`, không ghi đè lịch sử. Khi Run All notebook, phần LR cũng chạy lịch thử này; không cần chạy thêm CLI nếu đã có kết quả notebook.

Chạy lại notebook tái tạo `datasets/train.csv`, `datasets/validation.csv`, `datasets/test.csv`, biểu đồ và báo cáo từ hai CSV gốc. Không sửa tay các file split; cả nhóm dùng cùng bản được sinh ra. File gốc được kiểm tra SHA-256 trước/sau khi chạy. Các thư viện được ghi phiên bản trong requirements.txt và audit; lần này kiểm chứng trên Python 3.12.

## 7. Example input-output

## 8. Results

Đã hoàn thiện chuẩn bị dữ liệu và EDA train của hai nguồn hiện có. Xem [kết quả và giới hạn](docs/stages/EDA.md). Phần LR from scratch có baseline, so sánh đặc trưng và tuning trên validation ở mục 8 của notebook; chưa đánh giá test hoặc chọn mô hình cuối toàn nhóm.

Đã tích hợp cập nhật main vào notebook tổng, thống nhất khóa khử trùng với preprocessing và tạo lại split/EDA. Không còn trùng chéo sau làm sạch; TF-IDF tạo được 58.990 cột và sẵn sàng bàn giao M3. Nhãn mô hình phải lấy từ `clean_splits` để khớp số dòng sau xử lý. Xem [trạng thái TV4](docs/stages/PREPROCESSING.md).

LR đã chạy 14 cấu hình: F1 spam validation từ baseline **0.9801** lên **0.9836** với unigram + đặc trưng TV4; accuracy **0.9910**. Model đã lưu/load lại để xác nhận kết quả. Xem [chi tiết và giới hạn](docs/algorithm/LOGISTIC_REGRESSION.md#7-kết-quả-lần-kiểm-chứng).

Đã ghép SVM từ main vào notebook: cấu hình C=1/lr=10/50 epoch trên unigram đạt F1 spam validation **0.9883**, accuracy **0.9936**. Bảng so sánh ghi rõ biểu diễn và phạm vi thử nghiệm của từng model. Chưa đánh giá test, chưa có NB/ensemble để chốt phương án toàn nhóm.

## 9. Limitations

## 10. Future improvements
