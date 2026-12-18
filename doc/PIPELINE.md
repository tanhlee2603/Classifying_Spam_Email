# Pipeline phân loại email spam — nhóm 7 người

Kế hoạch theo [đề bài](ML%20project_%20Classifying%20Spam%20Emails.pdf) và [quy tắc dự án](../agents/AGENTS.md). Tài liệu mô tả thiết kế để nhóm thực hiện; không phải kết quả đã chạy. Lịch và checkpoint đề xuất nằm trong [timeline](TIMELINE.md); chưa xác nhận hạn nộp chính thức.

## 1. Mục tiêu

Xây dựng quy trình phân loại nội dung email thành **spam (1)** hoặc **không spam (0)**, phù hợp bài tập môn học và nhóm đa số mới học.

Đầu ra cần đạt:

- Dữ liệu được kiểm tra và xử lý có thống kê, giữ nguyên bản gốc.
- Giai đoạn 1: chạy lại được luồng TF-IDF + 3 mô hình phân loại (**Naive Bayes**, **Logistic Regression**, **SVM**), chọn mô hình tốt nhất trên validation.
- Tách train/validation/test theo tỷ lệ **70% / 15% / 15%**, không rò rỉ dữ liệu.
- Có đánh giá trên test, phân tích lỗi, đóng gói/lưu mô hình cục bộ (`joblib`), ví dụ dự đoán email mới và báo cáo.
- Giai đoạn 2 (Additional Considerations): Feature Engineering mở rộng, Hyperparameter Tuning và Ensemble Methods được tách riêng sau khi Giai đoạn 1 chạy thông suốt.
- Mỗi người có đầu ra cụ thể, hiểu và giải thích được phần mình phụ trách.

Không đặt trước ngưỡng accuracy/F1 khi chưa có thực nghiệm hoặc yêu cầu giảng viên.

## 2. Input và output

| Công đoạn            | Input                                              | Output                                                                   |
| -------------------- | -------------------------------------------------- | ------------------------------------------------------------------------ |
| Đọc dữ liệu          | [CSV gốc](../dataset/emails.csv) có cột text, spam | Bảng dữ liệu và thông tin schema                                         |
| EDA                  | Dữ liệu gốc                                        | Thống kê nhãn, thiếu, trùng, độ dài, 4 tiêu chí PDF và biểu đồ cần thiết |
| Kiểm tra và làm sạch | Nội dung email và nhãn                             | Dữ liệu hợp lệ, văn bản đã làm sạch, thống kê dòng bị loại               |
| Chia tập             | Dữ liệu sau xử lý thiếu, trùng và nhãn mâu thuẫn   | Ba tập train/validation/test, gồm văn bản và nhãn tương ứng              |
| TF-IDF               | Văn bản ba tập                                     | Vectorizer đã fit trên train và ba ma trận đặc trưng thưa có cùng số cột |
| Huấn luyện           | Đặc trưng và nhãn train                            | 3 mô hình đã fit (Naive Bayes, Logistic Regression, SVM)                 |
| Validation           | 3 mô hình và đặc trưng validation                  | Bảng so sánh metric validation và mô hình/cấu hình được chốt             |
| Kiểm thử cuối        | Mô hình đã chốt và tập test                        | Metric test, confusion matrix và phân tích lỗi                           |
| Dự đoán mới          | Pipeline đã fit (lưu `joblib`) + chuỗi email       | Nhãn 0/1 và diễn giải; lỗi rõ nếu đầu vào không hợp lệ                   |

Các bảng dữ liệu trung gian được giữ trong bộ nhớ notebook (chưa bắt buộc xuất CSV đã xử lý). Riêng mô hình đã chốt được đóng gói cùng vectorizer thành `sklearn.pipeline.Pipeline` và lưu cục bộ bằng `joblib` để phục vụ dự đoán mới. Mọi số lượng và kết quả trong báo cáo phải lấy từ lần chạy thực tế.

## 3. Features

### Chức năng chính

- Khám phá chất lượng, phân bố dữ liệu và đánh giá theo 4 tiêu chí PDF (Size, Quality, Diversity, Relevance).
- Kiểm tra nhãn, nội dung thiếu/rỗng, trùng và nhãn mâu thuẫn.
- Làm sạch văn bản bằng cùng một quy trình.
- Chia dữ liệu phân tầng, tái lập được.
- Huấn luyện và so sánh 3 mô hình (**Naive Bayes**, **Logistic Regression**, **SVM**) trên validation để chốt mô hình tốt nhất, sau đó đánh giá test cuối.
- Phân tích false positive (email thường bị báo spam) và false negative (spam bị bỏ sót).
- Đóng gói `Pipeline` đã fit bằng `joblib` và phân loại email mới.

### Đặc trưng cho mô hình

- Giai đoạn 1 dùng `TfidfVectorizer()` từ nội dung `text`; nhãn đích là `spam`.
- So sánh 3 mô hình theo đề bài: `MultinomialNB()` (baseline), `LogisticRegression()`, và `LinearSVC()` (hoặc `SVC`).
- Không dùng nhãn `spam` làm đặc trưng đầu vào.
- Chưa thêm đặc trưng người gửi, tiêu đề riêng hoặc người nhận vì schema hiện chỉ có `text` và `spam` (kiểm tra trong EDA xem `text` có tiền tố `Subject:` hay không).
- Các mục **Additional Considerations** trong PDF (Feature Engineering: `CountVectorizer`/Word frequency, n-grams, trích xuất tần suất ký tự `!`, `$` trước khi bỏ dấu câu; Hyperparameter Tuning: `alpha`, `C`; Ensemble Methods: `VotingClassifier`, Random Forest / Boosting) được tách sang **Giai đoạn 2**, chưa xử lý ngay ở Giai đoạn 1.

## 4. Constraints

### Dữ liệu và tiền xử lý

- Giữ nguyên CSV gốc, xử lý trên dữ liệu đã nạp. Nhãn `0` là không spam, `1` là spam.
- EDA mô tả dữ liệu và phát hiện vấn đề chất lượng; không dùng điểm hoặc lỗi trên test để điều chỉnh mô hình.
- Loại và thống kê dòng thiếu/rỗng, sai kiểu văn bản hoặc nhãn ngoài 0/1; không tự gán nhãn.
- Làm sạch tối thiểu bằng một hàm dùng chung: bỏ thẻ HTML, chuyển chữ thường, chuẩn hóa khoảng trắng, bỏ dấu câu (punctuation) và tùy chọn loại stop words. Loại và thống kê nội dung rỗng sau làm sạch.
- Xử lý trùng trước khi chia tập, theo nội dung đã làm sạch: cùng nhãn giữ một bản; có nhãn mâu thuẫn loại cả nhóm và báo số lượng.

### Chia tập và học từ dữ liệu

- Tỷ lệ 70/15/15 tính trên dữ liệu hợp lệ sau xử lý, không phải số dòng CSV ban đầu.
- Dùng `train_test_split` hai lần: lần đầu `test_size=0.30`; lần sau `test_size=0.50` trên phần 30% còn lại.
- Cả hai lần dùng `random_state=42` và `stratify` theo nhãn của phần đang chia. Ghi số dòng và tỷ lệ nhãn thực tế do có làm tròn.
- Kiểm tra không trùng nội dung giữa bất kỳ hai tập nào.
- TF-IDF chỉ `fit_transform` trên train; validation, test và email mới chỉ `transform`. Giữ ma trận dạng thưa, không chuyển toàn bộ sang dạng đặc không cần thiết.
- Giai đoạn 1 huấn luyện và so sánh 3 mô hình (Naive Bayes, Logistic Regression, SVM) bằng validation với cấu hình cơ bản; chưa thực hiện tuning sâu, feature engineering mở rộng hay ensemble. Các bước mở rộng ở Giai đoạn 2 chỉ được chọn bằng validation hoặc cross-validation trên train; mọi bước học từ dữ liệu phải được fit trong phần huấn luyện tương ứng.
- Giữ test riêng đến khi cấu hình đã chốt; không sửa mô hình theo điểm test và không tự huấn luyện lại trên train + validation trong baseline này.

### Phạm vi thực hiện

- Chạy cục bộ, chưa thêm website, API, deep learning, GPU hoặc checkpoint huấn luyện dài.
- Không thêm phụ thuộc chỉ để đáp ứng cấu trúc mẫu; phụ thuộc mới phải được duyệt và ghi vào requirements.txt.
- Không ghi thông tin nhạy cảm, đóng góp giả hoặc kết quả chưa đo.
- Không tự điền ngày hoàn thành hoặc hạn nộp chưa được xác nhận.
- Nguồn Kaggle do thành viên cung cấp; chưa đối chiếu CSV hoặc xác minh giấy phép trong lần lập pipeline này.

## 5. Architecture

Kiến trúc là một luồng xử lý cục bộ với hai nhánh huấn luyện/đánh giá và dự đoán mới:

```text
CSV
 ↓
Kiểm tra → Làm sạch → Xử lý trùng
 ↓
Chia 70/15/15
 ├─ Train → Fit TF-IDF → Train Naive Bayes / Logistic Regression / SVM
 ├─ Validation → Transform bằng TF-IDF đã fit → So sánh 3 mô hình & chốt cấu hình
 └─ Test → Transform bằng TF-IDF đã fit → Đánh giá cuối mô hình đã chốt

Email mới
 ↓
Kiểm tra đầu vào → Cùng hàm làm sạch
 ↓
Pipeline đã fit (load từ joblib) → Nhãn và diễn giải
```

Dùng [notebook hiện có](../classifying_spam_email.ipynb) làm điểm chạy và trình bày chính. Các module ở phần sau là khối trách nhiệm, chưa bắt buộc tương ứng với file Python hoặc thư mục src.

Các kết quả validation/test phải được ghi riêng: accuracy, precision, recall, F1 cho spam (`pos_label=1`) và confusion matrix theo nhãn `[0, 1]`. Nếu không có dự đoán spam, dùng `zero_division=0` khi tính precision/F1 và giải thích trường hợp này.

Dự đoán mới nhận một chuỗi, trả nhãn 0/1 và diễn giải không spam/spam. Kiểm tra sai kiểu, rỗng trước/sau làm sạch; không fit lại vectorizer hoặc mô hình.

## 6. Modules và phân công

| Module | Người phụ trách | Trách nhiệm và đầu ra bàn giao |
| --- | --- | --- |
| Data, Quality & Preprocessing | TV1 — Thái Nguyễn | Đọc dữ liệu, EDA (kèm 4 tiêu chí Size, Quality, Diversity, Relevance, xác minh nguồn, kiểm tra `Subject:`); kiểm tra nhãn, thiếu, trùng, nhãn mâu thuẫn; viết hàm làm sạch dùng chung (HTML, chữ thường, khoảng trắng, dấu câu, stop words) và thống kê dòng bị loại |
| Split & Features | TV4 — Huỳnh Hương | Ba tập 70/15/15, kiểm tra không trùng, fit TF-IDF trên train và transform validation/test |
| Model 1 — Naive Bayes | TV2 — Thế Anh | Huấn luyện `MultinomialNB` trên train, đánh giá trên validation (baseline) |
| Model 2 — Logistic Regression | TV3 — Minh Quân | Huấn luyện `LogisticRegression` trên train, đánh giá trên validation |
| Model 3 — SVM & Chốt model | TV5 — Long | Huấn luyện `LinearSVC`/`SVC` trên train, đánh giá trên validation; tổng hợp bảng so sánh 3 mô hình để chốt cấu hình tốt nhất |
| Final Evaluation | TV6 — Kha Bình | Đánh giá mô hình đã chốt trên test cuối (và đối chiếu baseline), confusion matrix, phân tích lỗi và giới hạn |
| Deployment & Integration | TV7 — Quyền Anh | Đóng gói `Pipeline` đã fit lưu bằng `joblib`, viết hàm load model dự đoán mới, tích hợp notebook, hướng dẫn chạy và kiểm tra toàn luồng |

### Giai đoạn 2 (Additional Considerations — tách riêng, chưa làm ngay)

Sau khi Giai đoạn 1 hoàn tất, có thể mở rộng trên **train/validation** (không chạm tập test khi chưa chốt):
- **Feature Engineering** *(TV4 chủ trì, phối hợp TV1)*: Thử `CountVectorizer` (Word frequency), n-grams và trích xuất tần suất ký tự (`!`, `$`, chữ hoa) trước khi xóa dấu câu.
- **Hyperparameter Tuning** *(TV2, TV3, TV5 tự tune mô hình phụ trách)*: Tinh chỉnh `alpha` (NB), `C` (LR/SVM) bằng validation hoặc cross-validation trên train.
- **Ensemble Methods** *(nhóm mô hình TV2, TV3, TV5)*: Thử `VotingClassifier` hoặc Random Forest / Boosting.

### Cách phối hợp

- Mỗi người viết phần báo cáo tương ứng, hiểu và giải thích được code mình phụ trách. TV7 (Quyền Anh) ghép bài, không viết thay toàn bộ báo cáo.
- Một thành viên khác chạy lại độc lập theo README; mỗi người phối hợp kiểm tra phần liền trước hoặc liền sau mình.
- Làm trên nhánh riêng, commit theo công việc với mô tả cụ thể. Bàn giao nêu phần thay đổi, input/output, cách kiểm tra và kết quả thực tế.
- Chỉ ghép lần lượt các phần notebook đã hoàn thành theo thứ tự pipeline; không ghi đè toàn bộ notebook của nhau. Đọc diff, xử lý conflict trước khi tích hợp.
- TV1 (Thái Nguyễn) bắt đầu xử lý dữ liệu thật và chốt hàm làm sạch; TV4 (Huỳnh Hương) chia tập và xuất ma trận TF-IDF chuẩn. Nhóm mô hình TV2 (Thế Anh), TV3 (Minh Quân), TV5 (Long) dùng chung ma trận TF-IDF từ TV4 và cùng một hàm tính metric để chạy song song 3 mô hình trên validation. Các thành viên sau có thể chuẩn bị code khung và kiểm tra nhỏ song song, nhưng chỉ ghi kết quả cuối khi chạy trên dữ liệu thật đã tích hợp.
- Khi yêu cầu thay đổi, cập nhật thống nhất tài liệu và đầu ra bàn giao; không tự mở rộng phạm vi.

## 7. Milestones và nghiệm thu

| Mốc | Điều kiện hoàn thành | Phụ thuộc | Phụ trách chính |
| --- | --- | --- | --- |
| M1 — Hiểu dữ liệu | Có EDA, schema, ý nghĩa nhãn, 4 tiêu chí PDF và trạng thái xác minh nguồn | CSV | TV1 — Thái Nguyễn |
| M2 — Dữ liệu sẵn sàng | Có hàm làm sạch, thống kê dòng loại; không còn nhóm trùng/mâu thuẫn chưa xử lý | M1 | TV1 — Thái Nguyễn |
| M3 — Tập và đặc trưng | Ba tập 70/15/15, không trùng nội dung, TF-IDF chỉ fit trên train | M2 | TV4 — Huỳnh Hương |
| M4 — Mô hình & Validation | Đủ 3 mô hình (NB, LR, SVM) đã fit, bảng so sánh validation và mô hình được chốt | M3 | TV2 — Thế Anh, TV3 — Minh Quân, TV5 — Long |
| M5 — Đánh giá cuối | Đủ metric test, confusion matrix theo nhãn [0, 1] và phân tích lỗi | M4 | TV6 — Kha Bình |
| M6 — Bàn giao & Deploy | Lưu/load `Pipeline` qua `joblib`, dự đoán mới chạy được, notebook chạy từ kernel sạch, tài liệu thống nhất | M5 | TV7 — Quyền Anh và cả nhóm |

Đây là điều kiện hoàn thành dự kiến, chưa đánh dấu mốc nào đã xong. Xem [timeline và checkpoint](TIMELINE.md) để biết lịch bàn giao nội bộ; ngày và trạng thái checkpoint được quản lý tại đó.

### Kiểm tra bắt buộc khi thực hiện

- [ ] CSV gốc không thay đổi; có thống kê dữ liệu trước/sau xử lý.
- [ ] Xử lý rõ nội dung sai kiểu, thiếu, rỗng, chỉ có khoảng trắng hoặc HTML.
- [ ] Kiểm tra nội dung trùng cùng nhãn và nhóm nhãn mâu thuẫn.
- [ ] Không trùng nội dung giữa ba tập; ghi số dòng và tỷ lệ nhãn thực tế.
- [ ] TF-IDF chỉ fit trên train; cấu hình chốt trước khi đánh giá test cuối.
- [ ] Kết quả validation/test riêng, confusion matrix có nhãn rõ; xử lý trường hợp không có dự đoán spam.
- [ ] Ví dụ dự đoán email mới dùng lại `Pipeline` đã fit (load từ `joblib`); đầu vào lỗi được báo rõ.
- [ ] Notebook chạy từ kernel sạch, có môi trường/phụ thuộc thực tế và người khác chạy lại được theo README.
- [ ] Báo cáo dùng số liệu thực đo, nêu giới hạn và đóng góp được xác nhận; AI_USAGE giữ ngắn.

Phân tích false positive/false negative của test cuối dùng để nêu giới hạn và hướng nghiên cứu sau, không tiếp tục chọn mô hình trên cùng tập test.

## 8. Risks và cách xử lý

| Rủi ro | Cách xử lý |
| --- | --- |
| Rò rỉ dữ liệu do nội dung trùng hoặc fit trước chia | Xử lý trùng trước chia, kiểm tra ba tập và chỉ fit trên train |
| Nhãn mất cân bằng, accuracy gây hiểu nhầm | Chia phân tầng; báo precision, recall, F1 spam và confusion matrix |
| Tối ưu theo test | Chốt cấu hình bằng validation; không điều chỉnh theo test cuối |
| Làm sạch mất tín hiệu hoặc sinh văn bản rỗng | Giữ tiền xử lý tối thiểu; kiểm tra trước/sau và báo số dòng bị loại |
| Không đủ mẫu mỗi nhãn hoặc từ vựng rỗng | Báo nguyên nhân; không âm thầm đổi cách chia hoặc tham số |
| Conflict notebook, môi trường khác nhau | Ghép lần lượt, ghi phụ thuộc/môi trường và chạy lại từ kernel sạch |
| Nút cổ chai ở đầu luồng dữ liệu | TV1 (Thái Nguyễn) gộp 3 bước đầu nên cả TV4–TV7 phụ thuộc; cần hoàn thành sớm và chốt giao diện hàm sạch trước |
| Nguồn/giấy phép chưa được xác minh | Ghi đúng nguồn do thành viên cung cấp và trạng thái chưa đối chiếu |
| Không chạy được kiểm chứng | Ghi nguyên nhân và phần chưa kiểm tra; không tuyên bố kết quả thành công |

Tài liệu này chỉ chốt thiết kế và phân công; lịch đề xuất được quản lý trong [timeline](TIMELINE.md). Chưa viết code ML, chạy mô hình hoặc xác minh nguồn/giấy phép trong lần lập tài liệu này.
