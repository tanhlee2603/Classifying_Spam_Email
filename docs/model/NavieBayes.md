# Báo cáo mô hình — Multinomial Naive Bayes

Tài liệu báo cáo kết quả thực nghiệm cho mô hình **Multinomial Naive Bayes (`MultinomialNB`)** theo [kế hoạch pipeline](../PIPELINE.md), [quy tắc báo cáo kết quả](../../agents/rules/RESULTS_REPORTING.md) và [mẫu thí nghiệm](../../agents/templates/EXPERIMENT_TEMPLATE.md).

> **Trạng thái:** Đã chạy thử nghiệm Baseline và Hyperparameter Tuning (`alpha`) trên tập `validation` của [classifying_spam_email.ipynb](../../notebook/classifying_spam_email.ipynb) (nhánh `DefineProblem`). Chưa đánh giá trên `test`.

## 1. Thông tin chung & phạm vi

- **Mô hình:** `MultinomialNB` (`scikit-learn 1.10.0`, `pandas 3.1.2`).
- **Vai trò trong pipeline:** Mô hình baseline, thử nghiệm tuning `alpha` trên `validation` và làm thành phần cho bước ensemble về sau.
- **Tài liệu liên quan:** [Define_Problem.md](../Project/Define_Problem.md), [Design.md](../Project/Design.md), [EDA.md](../EDA.md), [PIPELINE.md](../PIPELINE.md).

## 2. Thiết lập & chống rò rỉ dữ liệu

- **Dữ liệu & chia tập thực tế khi chạy notebook:** `datasets/emails.csv` (5.728 dòng), chia phân tầng 70/15/15 với `random_state=42`:
  - `train`: 4.009 dòng (tỷ lệ `ham`: 76,1%, `spam`: 23,9%)
  - `validation`: 859 dòng (654 `ham`, 205 `spam` — 23,9% `spam`)
  - `test`: 860 dòng (tỷ lệ `ham`: 76,0%, `spam`: 24,0%) — **chưa sử dụng để giữ độc lập đánh giá cuối**.
  *(Lưu ý: Notebook trên nhánh hiện tại đang chạy trực tiếp trên `emails.csv`, chưa chuyển sang bộ gộp 10.407 dòng của `datasets/train.csv` / `validation.csv` / `test.csv`.)*
- **Biểu diễn đặc trưng:** `TfidfVectorizer(stop_words='english', max_features=5000)`, chỉ `fit_transform` trên `X_train` và `transform` trên `X_val`.
- **Tham số mô hình:**
  - Trước tuning (Baseline): `MultinomialNB(alpha=1.0)`
  - Sau tuning: Quét `alpha` trong `[0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]` và chọn cấu hình có `val_f1_spam` cao nhất (`alpha=0.05`).

## 3. Kết quả đánh giá trên Validation (Trước vs Sau Tuning)

| Cấu hình | Tập đánh giá | Accuracy | Precision spam | Recall spam | F1 spam | Thời gian train (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline `MultinomialNB(alpha=1.0)` | `train` | — | — | — | 0.9756 | 0.0023 |
| **Trước tuning:** `MultinomialNB(alpha=1.0)` | `validation` | **0.9744** | **0.9741** | **0.9171** | **0.9447** | 0.0023 |
| **Sau tuning:** `MultinomialNB(alpha=0.05)` | `validation` | **0.9872** | **0.9899** | **0.9561** | **0.9727** | 0.0026 |
| **Chênh lệch (Sau − Trước)** | `validation` | **+0.0128** | **+0.0158** | **+0.0390** | **+0.0280** | — |

- **Cách tính metric:** `pos_label=1` (lớp `spam`), `zero_division=0`.
  - **Precision spam:** Phản ánh độ chính xác của cảnh báo spam (tăng từ `0.9741` lên `0.9899`, giảm báo nhầm email thường thành spam).
  - **Recall spam:** Phản ánh tỷ lệ spam được tìm thấy (tăng mạnh từ `0.9171` lên `0.9561`, bắt thêm được 8 email spam bị bỏ sót ở baseline).

### Chi tiết `classification_report` & `confusion_matrix` (`## 3. Model Evaluation`)

- **Trước tuning (`alpha=1.0`)** — thứ tự nhãn `[0, 1]` = `[ham, spam]`:
  - `ham (0)`: precision `0.9745`, recall `0.9924`, f1-score `0.9833` (`support=654`)
  - `spam (1)`: precision `0.9741`, recall `0.9171`, f1-score `0.9447` (`support=205`)
  - Confusion matrix: `[[649, 5], [17, 188]]` (TN=649, FP=5, FN=17, TP=188)

- **Sau tuning (`alpha=0.05`)** — thứ tự nhãn `[0, 1]` = `[ham, spam]`:
  - `ham (0)`: precision `0.9864`, recall `0.9969`, f1-score `0.9916` (`support=654`)
  - `spam (1)`: precision `0.9899`, recall `0.9561`, f1-score `0.9727` (`support=205`)
  - Confusion matrix: `[[652, 2], [9, 196]]` (TN=652, FP=2, FN=9, TP=196)

## 4. Lịch sử thử nghiệm Hyperparameter Tuning (`alpha`)

| Lần thử | `alpha` | `train_f1_spam` | `val_accuracy` | `val_precision_spam` | `val_recall_spam` | `val_f1_spam` | Thời gian train (s) | Ghi chú |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1.00 | 0.9756 | 0.9744 | 0.9741 | 0.9171 | 0.9447 | 0.0023 | Baseline |
| 2 | 0.01 | 0.9879 | 0.9849 | 1.0000 | 0.9366 | 0.9673 | 0.0019 | Precision đạt 1.0 nhưng Recall thấp hơn 0.05 |
| **3** | **0.05** | **0.9874** | **0.9872** | **0.9899** | **0.9561** | **0.9727** | **0.0026** | **Tốt nhất theo `val_f1_spam`** |
| 4 | 0.10 | 0.9853 | 0.9860 | 0.9849 | 0.9561 | 0.9703 | 0.0017 | — |
| 5 | 0.20 | 0.9837 | 0.9860 | 0.9754 | 0.9659 | 0.9706 | 0.0016 | Recall cao nhất (0.9659) |
| 6 | 0.50 | 0.9810 | 0.9825 | 0.9750 | 0.9512 | 0.9630 | 0.0016 | — |
| 7 | 2.00 | 0.9622 | 0.9639 | 0.9888 | 0.8585 | 0.9191 | 0.0016 | Làm trơn quá mức, tụt Recall |
| 8 | 5.00 | 0.8511 | 0.9290 | 1.0000 | 0.7024 | 0.8252 | 0.0017 | Underfit rõ rệt |

## 5. Cách chạy lại

1. Cài phụ thuộc theo [requirements.txt](../../requirements.txt) (đã kiểm chứng trên `.venv` với `pandas 3.1.2`, `scikit-learn 1.10.0`).
2. Mở [classifying_spam_email.ipynb](../../notebook/classifying_spam_email.ipynb), chọn đúng kernel Python rồi **Restart Kernel → Run All**.
3. Xem bảng `history_df` ở cell `### 2.1 Naive Bayes` và bảng so sánh cùng `classification_report` / `confusion_matrix` ở cell `## 3. Model Evaluation`.

## 6. Kết luận & giới hạn

- **Kết luận:** Giảm tham số làm trơn Laplace từ `alpha=1.0` xuống `alpha=0.05` giúp `MultinomialNB` cải thiện rõ rệt trên `validation`: `F1 spam` tăng từ `0.9447` lên `0.9727` (+0.0280), giảm cả FP (`5 → 2`) và FN (`17 → 9`). Khi tăng `alpha >= 2.0`, mô hình bị làm trơn quá mức khiến `Recall spam` giảm mạnh.
- **Giới hạn đã biết:**
  - Kết quả trên chạy trên split từ `datasets/emails.csv` (4.009 train / 859 val) theo code hiện tại của notebook; cần chạy lại khi đồng bộ sang bộ gộp 10.407 dòng (`train.csv` / `validation.csv`).
  - Trong notebook hiện tại, cell `33` (`df.drop_duplicates`) chạy sau khi đã `train_test_split` từ `df`, và cell `35` thống kê `top_words` trên `df` (chưa tách riêng chỉ trên `train`).
  - Chưa đánh giá trên tập `test` và chưa so sánh với `LogisticRegression` / `LinearSVC`.
