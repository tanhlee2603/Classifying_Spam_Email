# Define Problem — Classifying Spam Email

Tài liệu định nghĩa bài toán tổng hợp từ [đề bài PDF](ML%20project_%20Classifying%20Spam%20Emails.pdf), [kế hoạch pipeline](../PIPELINE.md), [báo cáo EDA](../EDA.md), [bàn giao TV1](../TV1.md), [timeline](../TIMELINE.md), [quy tắc dự án](../../agents/AGENTS.md), [README](../../README.md) và [requirements.txt](../../requirements.txt).

## Project name

**Classifying Spam Email** (Phân loại Email Spam)

## Problem

Xây dựng hệ thống học máy phân loại nhị phân nội dung email tiếng Anh thành **spam (`1`)** và **không spam / ham (`0`)** theo đề bài *PRACTICE 1: CLASSIFYING SPAM EMAILS*.

- **Bối cảnh & ứng dụng thực tế (theo đề bài PDF):** Lọc tự động email rác ra khỏi hộp thư đến (*email filtering*).
- **Dữ liệu hiện có:** Gộp từ 2 nguồn Kaggle ([emails.csv](../../datasets/emails.csv) — 5.728 dòng; [spam_ham_dataset.csv](../../datasets/spam_ham_dataset.csv) — 5.171 dòng). Sau kiểm tra schema/nhãn và khử trùng bằng khóa chuẩn hóa (`content_keys`), còn **10.407 nội dung duy nhất** (loại 492 dòng trùng, 0 dòng lỗi, 0 nhóm mâu thuẫn nhãn; có 19 nội dung xuất hiện ở cả hai nguồn), chia phân tầng 70/15/15 (`random_state=42`) thành:
  - [train.csv](../../datasets/train.csv): 7.284 dòng (5.304 ham, 1.980 spam — 27,18% spam)
  - [validation.csv](../../datasets/validation.csv): 1.561 dòng (1.137 ham, 424 spam)
  - [test.csv](../../datasets/test.csv): 1.562 dòng (1.137 ham, 425 spam)
- **Thách thức & giới hạn dữ liệu:**
  - Mất cân bằng nhãn (27,18% spam trên `train`).
  - Nguy cơ rò rỉ dữ liệu (data leakage) nếu tiền xử lý, chọn đặc trưng hoặc fit vectorizer trước khi chia tập.
  - Lệch nguồn thu thập: tỷ lệ spam khác nhau giữa hai nguồn (24,73% ở `emails.csv` vs 29,94% ở `spam_ham_dataset.csv`) và từ vựng đặc thù nguồn (`enron`, `ect` trong ham).
  - Thiếu metadata gửi/nhận: đề bài PDF nêu sender/recipient info, nhưng hai CSV hiện có chỉ gồm văn bản `text` và nhãn `spam` (tiền tố `Subject:` xuất hiện ở 100% email `train`, tín hiệu HTML là 0%).

## Target users

- **Hiện tại (phạm vi đồ án nhóm):** Nhóm phát triển 7 thành viên (TV1–TV7 theo [PIPELINE.md](../PIPELINE.md)) sử dụng để chuẩn bị dữ liệu, huấn luyện, đối chiếu mô hình và đánh giá cục bộ.
- **Chưa xác định:** Đối tượng người dùng cuối (end-users) và kịch bản tích hợp vận hành thực tế chưa được chốt trong tài liệu dự án (xem ghi chú tại [note.md](../../note.md)).

## Input/output

| Giai đoạn | Input | Output |
| --- | --- | --- |
| Chuẩn bị dữ liệu & EDA *(đã hoàn thành)* | Hai file CSV gốc (`text`, `spam` / `label_num`, `label`) trong `datasets/` | Ba tập cố định `train.csv`, `validation.csv`, `test.csv`; báo cáo [EDA.md](../EDA.md), 5 biểu đồ PNG, CSV thống kê và manifest kiểm toán [data_audit.json](../../reports/eda/data_audit.json) |
| Preprocessing & Feature Extraction *(chưa triển khai)* | Văn bản `text` từ `train`, `validation`, `test` và kết luận EDA | Hàm/quy trình làm sạch dùng chung; vectorizer TF-IDF fit trên `train`; ma trận thưa cùng số cột cho ba tập |
| Huấn luyện, Tuning & Chốt mô hình *(chưa triển khai)* | Đặc trưng và nhãn `spam` của `train` / `validation` | Baseline (`MultinomialNB`, `LogisticRegression`, `LinearSVC`), kết quả Feature Engineering, Hyperparameter Tuning, Ensemble (`VotingClassifier` hard voting), bảng so sánh `validation` và `sklearn Pipeline` chốt lưu bằng `joblib` |
| Kiểm thử cuối & Dự đoán mới *(chưa triển khai)* | Mô hình đã chốt + `test.csv`, hoặc chuỗi email mới (`text`) | Metric trên `test`, confusion matrix `[0, 1]`, phân tích lỗi; nhãn `0`/`1` kèm diễn giải cho email mới (hoặc báo lỗi rõ nếu đầu vào rỗng/sai kiểu) |

## Core feature

1. **Thu thập, kiểm tra đầu vào & chia tập chống leakage** *(đã hoàn thành)*: Thống nhất schema (`text`, `spam`, `source`, `record_id`), loại bản ghi lỗi/trùng/mâu thuẫn nhãn và chia phân tầng 70/15/15 ([src/data.py](../../src/data.py), [src/split.py](../../src/split.py), kiểm thử tại [test_data_preparation.py](../../tests/test_data_preparation.py)).
2. **EDA trên tập train & kiểm toán tái lập** *(đã hoàn thành)*: Thống kê nhãn, độ dài, top token, phân bố nguồn, dấu hiệu văn bản (`HTML`, `Subject:`, `!`, `$`), đánh giá 4 tiêu chí PDF (*Size, Quality, Diversity, Relevance*) và ghi SHA-256 vào `data_audit.json` ([src/eda.py](../../src/eda.py), [classifying_spam_email.ipynb](../../notebook/classifying_spam_email.ipynb)).
3. **Preprocessing & Feature Extraction** *(chưa triển khai — TV4)*: Làm sạch văn bản nhất quán, kiểm tra trùng chéo/rỗng sau xử lý; TF-IDF unigram làm mốc và thử nghiệm bigram, độ dài, tần suất `!`/`$`/`HTML` (trích trước khi xóa dấu câu).
4. **Phát triển & lựa chọn mô hình** *(chưa triển khai — TV2, TV3, TV4, TV5)*: So sánh `MultinomialNB`, `LogisticRegression`, `LinearSVC` từ baseline đến Feature Engineering, Tuning (`alpha`, `C`) và Ensemble (`VotingClassifier`), chốt phương án trên `validation`.
5. **Đánh giá cuối, đóng gói & dự đoán mới** *(chưa triển khai — TV6, TV7)*: Đánh giá một lần trên `test`, phân tích lỗi, đóng gói `sklearn Pipeline` bằng `joblib` và dự đoán email mới không fit lại.

## Technology constraints

- **Ngôn ngữ & thư viện cố định:** Python (đã kiểm chứng trên Python 3.12) với các phiên bản khóa trong [requirements.txt](../../requirements.txt): `numpy==2.2.6`, `pandas==2.2.3`, `scikit-learn==1.10.0`, `matplotlib==3.9.2`, `nbformat==5.10.4`, `nbclient==0.10.2`, `ipykernel==6.29.5` (kèm `joblib` trong hệ sinh thái scikit-learn để lưu/tải mô hình).
- **Vận hành offline/cục bộ:** Không tự thêm website, API, dịch vụ triển khai hay GPU; không tải NLTK hoặc dữ liệu qua mạng khi chạy notebook. Mọi phụ thuộc mới phải được nhóm duyệt.
- **Tổ chức code & quy chuẩn:** Tách logic xử lý vào `src/`, notebook chỉ gọi module và hiển thị kết quả ([note.md](../../note.md)); tuân thủ quy tắc đặt tên/markdown/bảo mật trong [agents/AGENTS.md](../../agents/AGENTS.md) và [MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md).
- **Chống leakage & toàn vẹn dữ liệu:** Giữ nguyên CSV gốc (đối chiếu SHA-256); không sửa tay các file split; mọi bước học từ dữ liệu chỉ fit trên `train`; không dùng `test` để tuning hay chọn mô hình; không đưa dữ liệu nhạy cảm vào output hoặc Git.

## Evaluation criteria

- **Metric chọn phương án trên `validation`:** Ưu tiên **F1-score cho lớp spam (`pos_label=1`)**, báo kèm **Accuracy**, **Precision**, **Recall** (dùng `zero_division=0` nếu không có dự đoán spam và giải thích rõ). Nếu các phương án có điểm tương đương, ưu tiên mô hình đơn giản hơn.
- **Đánh giá cuối trên `test`:** Báo cáo đầy đủ các metric trên, **confusion matrix** theo thứ tự nhãn `[0, 1]`, phân tích lỗi và giới hạn mô hình.
- **Ngưỡng mục tiêu:** Chưa đặt ngưỡng Accuracy/F1 cố định khi chưa có yêu cầu cụ thể từ đề bài hoặc kết quả baseline thực nghiệm (theo [PIPELINE.md](../PIPELINE.md)).
