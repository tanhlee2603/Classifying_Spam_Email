# Design — Classifying Spam Email

Tài liệu thiết kế hệ thống được tổng hợp từ [Define_Problem.md](Define_Problem.md), [PIPELINE.md](../PIPELINE.md), [EDA.md](../EDA.md), [TIMELINE.md](../TIMELINE.md), [AGENTS.md](../../agents/AGENTS.md) và mã nguồn hiện có trong [src/](../../src/).

> Các phần thuộc **M1–M2** phản ánh code và dữ liệu đã triển khai; các phần thuộc **M3–M6** là thiết kế mục tiêu theo kế hoạch nhóm, chưa triển khai trong code.

## System Architecture

Hệ thống chạy hoàn toàn **cục bộ (offline)** trên Python, tổ chức theo kiến trúc hai pha (**Training Phase** và **Inference Phase**):

- **Tách biệt trách nhiệm (Separation of Concerns):** Logic xử lý nằm trong các module Python ở [src/](../../src/); [classifying_spam_email.ipynb](../../notebook/classifying_spam_email.ipynb) chỉ gọi hàm, hiển thị bảng/biểu đồ; kết luận và tài liệu kỹ thuật lưu dưới dạng Markdown trong [docs/](../).
- **Training Phase:**
  1. Nạp và kiểm tra dữ liệu gốc → gộp nguồn, khử trùng, chia phân tầng 70/15/15 trước mọi bước phân tích sâu.
  2. EDA chỉ trên `train` → chốt hướng tiền xử lý và đề xuất đặc trưng.
  3. *(Thiết kế)* Đóng gói tiền xử lý + TF-IDF/đặc trưng + bộ phân loại (`MultinomialNB`, `LogisticRegression`, `LinearSVC` hoặc `VotingClassifier`) trong `sklearn Pipeline`, chọn phương án trên `validation`, đánh giá một lần trên `test`, lưu artifact bằng `joblib`.
- **Inference Phase *(thiết kế)*:** Nạp `sklearn Pipeline` tin cậy từ `joblib`, kiểm tra chuỗi email đầu vào, áp dụng đúng quy trình đã fit (không fit lại) để trả nhãn `0` (ham) / `1` (spam) kèm diễn giải.

## Modules

### Đã triển khai (M1–M2)

| Module | Vai trò |
| --- | --- |
| [src/data.py](../../src/data.py) | Đọc CSV, kiểm tra schema/nhãn/text hợp lệ, tạo khóa chuẩn hóa `content_keys`, phát hiện và loại nhóm mâu thuẫn nhãn, khử trùng giữa các nguồn và sinh thống kê `audit`. |
| [src/split.py](../../src/split.py) | Kiểm tra chống trùng `record_id` và `content_keys`, chia phân tầng 70/15/15 (`random_state=42`) thành `train`, `validation`, `test`. |
| [src/eda.py](../../src/eda.py) | Trích xuất tín hiệu văn bản (`characters`, `words`, `HTML`, `Subject:`, `!`, `$`), thống kê độ dài, tần suất token (`ENGLISH_STOP_WORDS`), vẽ 5 biểu đồ EDA, xuất CSV/PNG/[data_audit.json](../../reports/eda/data_audit.json) và [EDA.md](../EDA.md). |
| [tests/test_data_preparation.py](../../tests/test_data_preparation.py) | Kiểm thử đơn vị cho nạp dữ liệu, khử trùng, xử lý mâu thuẫn nhãn, chia tập và dựng biểu đồ/thống kê EDA. |

### Thiết kế dự kiến (M3–M6 — chưa tạo file)

| Thành phần dự kiến | Phụ trách | Vai trò |
| --- | --- | --- |
| `preprocessing` & `features` | TV4 | Làm sạch văn bản dùng chung cho 3 tập và email mới; kiểm tra trùng chéo/rỗng sau xử lý; fit TF-IDF trên `train` và thử nghiệm đặc trưng bổ sung (n-grams, độ dài, `!`/`$`/`HTML`). |
| `models` | TV2, TV3, TV5 | Huấn luyện baseline `MultinomialNB`, `LogisticRegression`, `LinearSVC`; tuning (`alpha`, `C`); thử nghiệm `VotingClassifier` (hard voting) và chốt phương án trên `validation`. |
| `evaluation` | TV6 | Tính Accuracy, Precision, Recall, F1 (`pos_label=1`, `zero_division=0`), confusion matrix `[0, 1]` và phân tích lỗi trên `test`. |
| `prediction` | TV7 | Lưu/tải `sklearn Pipeline` bằng `joblib`, kiểm tra đầu vào mới (rỗng/sai kiểu) và trả kết quả dự đoán. |

## Folder Structure

Cấu trúc thư mục thực tế hiện tại của dự án:

```text
Classifying_Spam_Email/
├── agents/                  # Quy tắc làm việc (AGENTS.md, rules/) và mẫu tài liệu (templates/)
├── datasets/                # CSV gốc (emails.csv, spam_ham_dataset.csv) và 3 tập split (train/validation/test.csv)
├── docs/                    # Tài liệu kỹ thuật (PIPELINE.md, EDA.md, TV1.md, TIMELINE.md, ML_PIPELINE.md)
│   └── Project/             # Tài liệu định nghĩa & thiết kế (Define_Problem.md, Design.md, đề bài PDF)
├── notebook/                # Notebook điều phối gọi module src/ và hiển thị biểu đồ
├── reports/
│   └── eda/                 # Đầu ra EDA: data_audit.json, CSV thống kê và figures/*.png
├── src/                     # Mã nguồn Python tái sử dụng (data.py, split.py, eda.py)
├── tests/                   # Unit test (test_data_preparation.py)
├── note.md                  # Ghi chú nhóm và danh sách đầu việc còn thiếu
├── README.md                # Tổng quan, hướng dẫn cài đặt, chạy và kiểm thử
└── requirements.txt         # Khóa phiên bản thư viện Python
```

*(Ở các mốc sau M3–M6, dự án sẽ bổ sung thêm module huấn luyện/đánh giá/dự đoán trong `src/`, test tương ứng trong `tests/` và artifact mô hình `.joblib` sau khi được nhóm thống nhất.)*

## Data flow

```text
datasets/emails.csv + datasets/spam_ham_dataset.csv
   │
   ▼  prepare_email_data() [src/data.py]
Kiểm tra schema/nhãn, loại dòng lỗi & mâu thuẫn nhãn, khử trùng (10.899 → 10.407 dòng)
   │
   ▼  split_data() [src/split.py] — 70 / 15 / 15, stratify=spam, seed=42
   ├──► datasets/train.csv (7.284)
   │       ├──► EDA [src/eda.py] → reports/eda/* + docs/EDA.md
   │       └──► [Thiết kế] Preprocessing + TF-IDF.fit_transform(train) → Train/Tuning/Ensemble
   ├──► datasets/validation.csv (1.561)
   │       └──► [Thiết kế] Cùng quy trình + TF-IDF.transform(val) → So sánh & chốt phương án
   └──► datasets/test.csv (1.562)
           └──► [Thiết kế] Cùng quy trình + TF-IDF.transform(test) → Đánh giá cuối (1 lần)
                                                                          │
                                                                          ▼
                                                  Email mới → sklearn Pipeline (joblib) → 0/1
```

**Nguyên tắc luồng dữ liệu:** Không sửa tay `train.csv` / `validation.csv` / `test.csv`; mọi bước học tham số (như TF-IDF, chọn từ vựng) chỉ fit trên `train`; kiểm tra trùng chéo giữa các tập sau preprocessing trước khi huấn luyện.

## Interfaces

### Giao diện module đã có

- **`src/data.py`**
  - `load_dataset(path=None) -> pd.DataFrame`: Đọc CSV (mặc định `datasets/emails.csv`), kiểm tra đủ cột `text`, `spam` (ném `ValueError` nếu thiếu).
  - `remove_duplicates(data) -> pd.DataFrame`: Loại dòng trùng nguyên bản.
  - `content_keys(text) -> pd.Series`: Chuẩn hóa chuỗi (chữ thường, gộp khoảng trắng, cắt đầu/cuối) làm khóa so khớp trùng.
  - `prepare_email_data(old, new) -> tuple[pd.DataFrame, dict]`: Kiểm tra và gộp 2 DataFrame nguồn (`emails.csv`, `spam_ham_dataset.csv`), trả về `(prepared_df, audit_dict)` với các cột `text`, `spam`, `source`, `record_id`; ném `ValueError` nếu thiếu cột hoặc không còn dòng hợp lệ.
- **`src/split.py`**
  - `split_data(data) -> dict[str, pd.DataFrame]`: Kiểm tra không trùng `record_id`/`content_keys` (ném `ValueError` nếu còn trùng), trả về dict `{"train", "validation", "test"}`.
- **`src/eda.py`**
  - `text_features(train) -> pd.DataFrame`: Trả về bảng `spam`, `source`, `characters`, `words`, `HTML`, `Subject:`, `!`, `$`.
  - `token_frequencies(train, top_n=15) -> pd.DataFrame`: Thống kê top token theo nhãn (`spam`, `token`, `count`, `per_1000_tokens`).
  - `length_statistics(train) -> pd.DataFrame`: Bảng mô tả độ dài ký tự và từ theo nhãn.
  - `plot_eda(train) -> dict[str, matplotlib.figure.Figure]`: Sinh 5 biểu đồ (`label_distribution`, `length_distribution`, `top_tokens`, `source_distribution`, `text_signals`).
  - `markdown_table(frame) -> str`: Chuyển DataFrame thành bảng Markdown.
  - `write_report(root, train, audit, splits) -> dict`: Ghi `data_audit.json`, CSV thống kê và [EDA.md](../EDA.md), trả về dict `manifest`.

### Giao diện thiết kế cho giai đoạn sau (M3–M6)

- **Pipeline huấn luyện & dự đoán:** Đóng gói toàn bộ bước tiền xử lý, trích xuất đặc trưng và mô hình thành một `sklearn.pipeline.Pipeline` duy nhất, lưu/nạp qua `joblib`.
- **Hợp đồng dự đoán email mới:** Nhận chuỗi văn bản `text` (hoặc danh sách chuỗi), kiểm tra đầu vào rỗng/sai kiểu (ném lỗi rõ ràng trước hoặc sau khi làm sạch) và trả về nhãn `0` hoặc `1` cùng thông tin diễn giải; tuyệt đối không gọi `fit` khi dự đoán.

## Milestones

Theo [PIPELINE.md](../PIPELINE.md) và [TIMELINE.md](../TIMELINE.md):

| Mốc | Nội dung & đầu ra chính | Phụ thuộc | Phụ trách | Trạng thái hiện tại |
| --- | --- | --- | --- | --- |
| **M1** | Collect hoàn tất: đủ file nguồn, schema/nhãn, danh sách nguồn và vấn đề còn mở | Nguồn dữ liệu | TV1 tổng hợp, cả nhóm hỗ trợ | Đã có 2 CSV nguồn và ghi nhận trong [TV1.md](../TV1.md) |
| **M2** | Kiểm tra đầu vào, split 70/15/15 cố định, EDA trên `train` và bàn giao hướng xử lý | M1 | TV1 | Đã sinh split, biểu đồ, [data_audit.json](../../reports/eda/data_audit.json) và [EDA.md](../EDA.md) |
| **M3** | Preprocessing dùng chung, kiểm tra trùng chéo/rỗng và TF-IDF ban đầu fit trên `train` | M2 | TV4 | Chưa triển khai |
| **M4** | Baseline (`NB`/`LR`/`SVM`), Feature Engineering, Tuning, Ensemble và chốt phương án bằng `validation` | M3 | TV4, TV2, TV3, TV5 (TV5 tổng hợp) | Chưa triển khai |
| **M5** | Đánh giá cuối trên `test`, confusion matrix và phân tích lỗi | M4 | TV6 | Chưa triển khai |
| **M6** | Đóng gói `joblib`, dự đoán mới, notebook gọi module chạy sạch và báo cáo thống nhất | M5 | TV7 và cả nhóm | Chưa triển khai |

*(Hạn collect là hết ngày 24/12/2026; lịch chi tiết cho M3–M6 chưa được nhóm chốt.)*

## Technical risk

| Rủi ro | Ảnh hưởng | Biện pháp kiểm soát |
| --- | --- | --- |
| **Data leakage trước/sau split** | Điểm `validation`/`test` cao giả tạo, không phản ánh thực tế | Split trước EDA/preprocessing; mọi bước học (TF-IDF) chỉ fit trên `train`; kiểm tra trùng chéo sau làm sạch văn bản. |
| **Lệch nguồn dữ liệu (`enron`, `ect`, tỷ lệ spam khác nhau)** | Mô hình học thuộc từ khóa nguồn thay vì đặc trưng spam tổng quát | Theo dõi phân bố nguồn trong EDA; không xóa máy móc tên riêng/từ phổ biến mà đánh giá tác động qua `validation`. |
| **Mất tín hiệu hoặc tạo chuỗi rỗng sau làm sạch** | Giảm hiệu năng hoặc lỗi runtime khi vector hóa/dự đoán | Trích tín hiệu `!`, `$`, `HTML` trước khi xóa dấu câu; thống kê số dòng rỗng theo từng tập và báo lỗi rõ khi dự đoán. |
| **Nhầm lẫn metric trên dữ liệu mất cân bằng (27,18% spam)** | Chọn nhầm mô hình thiên về lớp đa số `ham` | Chọn phương án bằng **F1 spam** kèm Precision/Recall và confusion matrix `[0, 1]`, không chỉ nhìn Accuracy. |
| **Tuning hoặc chọn mô hình dựa trên `test`** | Mất tính khách quan của đánh giá cuối | Giữ `test` tách biệt đến M5; mọi thử nghiệm đặc trưng, tuning và ensemble chỉ so sánh trên `validation`. |
| **Giới hạn Ensemble với `LinearSVC`** | `LinearSVC` không có `predict_proba` nên không dùng soft voting trực tiếp | Dùng hard voting trong `VotingClassifier` theo thiết kế ở [PIPELINE.md](../PIPELINE.md), không mặc định ensemble tốt hơn mô hình đơn. |
| **Sai lệch môi trường hoặc dữ liệu giữa thành viên** | Kết quả không tái lập được khi ghép module | Khóa phiên bản tại [requirements.txt](../../requirements.txt), kiểm tra SHA-256 trong `data_audit.json` và chạy lại notebook từ kernel sạch trước bàn giao. |
