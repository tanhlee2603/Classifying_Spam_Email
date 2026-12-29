# Pipeline phân loại email spam — nhóm 7 người

Kế hoạch theo [đề bài](<ML%20project_%20Classifying%20Spam%20Emails.pdf>), [ghi chú nhóm](../note.md) và [quy tắc dự án](../agents/AGENTS.md). Đây là thiết kế, chưa phải kết quả đã chạy. Lịch nằm trong [timeline](TIMELINE.md).

## 1. Mục tiêu

- Thu thập và thống nhất dữ liệu email có nhãn spam (1), không spam (0); giữ nguyên bản gốc và ghi nguồn.
- Phát triển và lựa chọn mô hình trong một luồng: baseline TF-IDF + Naive Bayes, Logistic Regression, SVM → Feature Engineering → Hyperparameter Tuning → Ensemble → chốt phương án bằng validation.
- Chia train/validation/test **70% / 15% / 15% trước EDA chi tiết và preprocessing mô hình**, tránh leakage.
- Đánh giá test cuối, phân tích lỗi, lưu/load mô hình bằng joblib và dự đoán email mới.
- Ghi kết quả từng thử nghiệm riêng để biết thay đổi nào có ích; chỉ đánh giá test sau khi chốt toàn bộ thử nghiệm.
- Mỗi thành viên có phần kỹ thuật và báo cáo tương ứng. Không tự đặt ngưỡng accuracy/F1 khi chưa có yêu cầu hoặc thực nghiệm.

## 2. Input và output

| Công đoạn                          | Input                                                    | Output                                                                                                                       |
| ------------------------------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Collect và thống nhất schema       | CSV hiện có và dữ liệu mới được phép sử dụng | Dữ liệu gốc theo nguồn, liên kết nguồn, mô tả nhãn và bảng thống nhất text/spam                                |
| Kiểm tra đầu vào                  | Bảng đã thống nhất                                  | Thống kê nguồn, schema, nhãn không hợp lệ, thiếu và trùng; dữ liệu đủ điều kiện chia tập                   |
| Split                                 | Dữ liệu đã kiểm tra trùng/nhóm                    | Ba tập train/validation/test 70/15/15, số dòng và nhãn thực tế                                                        |
| EDA sau split                         | Chủ yếu tập train                                     | Thống kê, biểu đồ, đánh giá Size/Quality/Diversity/Relevance và kết luận hướng xử lý, đề xuất đặc trưng |
| Preprocessing                         | Ba tập đã cố định và kết luận EDA trên train   | Hàm/quy trình dùng chung, dữ liệu xử lý của từng tập và thống kê ảnh hưởng                                   |
| TF-IDF                                | Văn bản đã xử lý                                   | Vectorizer fit trên train; ma trận thưa của ba tập có cùng số cột                                                   |
| Phát triển mô hình và validation | Đặc trưng train/validation và nhãn                  | Baseline ba mô hình, thử nghiệm đặc trưng/tuning/ensemble, bảng so sánh validation và phương án được chốt   |
| Kiểm thử cuối                      | Mô hình đã chốt và test                            | Metric, confusion matrix, phân tích lỗi và giới hạn                                                                    |
| Dự đoán mới                       | Pipeline đã fit và chuỗi email                       | Nhãn 0/1 và diễn giải; lỗi rõ nếu đầu vào không hợp lệ                                                          |

Không biến dự đoán của model thành nhãn thật để bổ sung dữ liệu. Dữ liệu ngoài đã gộp để chia tập không được gọi là bộ kiểm tra độc lập; nếu muốn external test, phải giữ riêng, không trùng và không dùng để train/chọn cấu hình.

## 3. Features

### Chức năng chính

- Collect từ Kaggle và nguồn ngoài phù hợp; chỉ gọi là scraping khi thực sự lấy dữ liệu tự động từ website.
- Thống nhất định dạng: dữ liệu có subject/body được ghép theo quy tắc cố định; dữ liệu text giữ nguyên nội dung. Ghi quy tắc ánh xạ nhãn và nguồn.
- Kiểm tra trùng giữa các nguồn, chia tập phân tầng và giữ nguyên tập chia cho cả ba mô hình.
- EDA trên train để hiểu phân bố, chất lượng và đề xuất hướng đi.
- Preprocessing nhất quán, TF-IDF chỉ học từ train.
- So sánh baseline, cải tiến đặc trưng, tuning và ensemble trên validation; chốt phương án trước đánh giá test cuối và dự đoán email mới.

### Đặc trưng và mô hình

- Đặc trưng ban đầu dùng TF-IDF từ text; spam là nhãn đích, không phải đặc trưng.
- Mô hình: MultinomialNB, LogisticRegression và LinearSVC (SVM tuyến tính).
- Kiểm tra tiền tố Subject: trong train trước khi đề xuất xử lý; không giả định CSV có cột người gửi/người nhận.
- Trong cùng luồng phát triển, thử đặc trưng phù hợp từ word frequency/CountVectorizer, n-grams hoặc tần suất ký tự !/$/chữ hoa; tuning alpha/C và thử ensemble. Không bắt buộc thử mọi biến thể; chỉ chọn bằng train/validation.

## 4. Constraints và chống leakage

### Trước split: chỉ collect và kiểm tra đầu vào

- Giữ nguyên [CSV hiện có](../datasets/emails.csv) và mọi file thu thập mới; ghi nguồn, ngôn ngữ, nhãn và tình trạng xác minh quyền sử dụng.
- Kiểm tra schema, nhãn thiếu/ngoài 0–1, text thiếu hoặc sai kiểu. Loại và thống kê dòng không đủ điều kiện; không tự gán nhãn.
- Kiểm tra trùng giữa các nguồn bằng khóa cố định (thống nhất xuống dòng, chữ thường và khoảng trắng), chỉ phục vụ phát hiện trùng/nhóm trước chia. Đây không phải bước học đặc trưng hoặc preprocessing mô hình.
- Cùng khóa và cùng nhãn giữ một bản; cùng khóa nhưng nhãn mâu thuẫn loại cả nhóm và báo số lượng. Không chia các bản của cùng email sang nhiều tập.
- Chưa phân tích từ phổ biến theo nhãn để chọn stop words/đặc trưng trên toàn bộ dữ liệu; chưa fit vectorizer.

### Split rồi EDA trên train

- Tỷ lệ 70/15/15 tính trên dữ liệu đủ điều kiện sau kiểm tra đầu vào.
- train_test_split hai lần: test_size=0.30, rồi test_size=0.50 trên phần còn lại; dùng random_state=42 và stratify theo nhãn của phần đang chia ở cả hai lần.
- Ghi số dòng, tỷ lệ nhãn và định danh dòng/nguồn của từng tập; số lượng có thể lệch nhẹ do làm tròn. Cố định tập chia để mọi thành viên dùng chung.
- EDA chi tiết trên train: nhãn, thiếu, trùng, độ dài, từ phổ biến, Subject: và bốn tiêu chí Size, Quality, Diversity, Relevance. Phân biệt số lượng nguồn ban đầu với thống kê trên train.
- Cuối EDA bắt buộc có kết luận: vấn đề quan sát được, preprocessing đề xuất, đặc trưng đề xuất, lý do và giới hạn. Chưa ghi đề xuất là cải thiện đã được chứng minh.
- Validation dùng để lựa chọn cấu hình sau khi train; test giữ riêng đến đánh giá cuối. Không khai thác từ/nhãn của test để thiết kế xử lý.

### Preprocessing sau EDA

- TV1 dừng ở bàn giao tập chia và kết luận EDA; TV4 thực hiện preprocessing và TF-IDF.
- Quy tắc cố định như bỏ HTML, chữ thường, khoảng trắng được áp dụng giống nhau trên cả ba tập và email mới.
- Quyết định bỏ dấu câu/stop words phải có lý do từ train; nếu giữ đặc trưng !/$/chữ hoa, trích từ văn bản trước khi xóa các tín hiệu đó.
- Bước học từ dữ liệu chỉ fit trên train. TF-IDF fit_transform trên train, chỉ transform validation/test và email mới; giữ ma trận thưa.
- Thống kê nội dung rỗng hoặc không hợp lệ sau preprocessing theo từng tập. Không gộp lại rồi chia lại tùy tiện để đạt điểm tốt hơn.
- Kiểm tra trùng chéo sau preprocessing. Nếu xuất hiện trùng mới giữa các tập, dừng huấn luyện, thống nhất lại quy tắc nhóm theo nội dung, tạo lại tập chia trước khi so sánh mô hình và ghi rõ lần chia cũ không còn dùng.
- Nếu không đủ mẫu để stratify hoặc từ vựng rỗng, báo nguyên nhân thay vì âm thầm đổi tham số.

### Đánh giá và phạm vi

- Giữ cùng tập chia và cách tính metric cho mọi thử nghiệm; khi so sánh ba mô hình trong một cấu hình đặc trưng, dùng cùng biểu diễn đầu vào. Chọn bằng F1 spam trên validation, xem thêm precision/recall; nếu bằng nhau, ưu tiên phương án đơn giản hơn.
- Không tuning theo test hoặc tự refit trên train + validation trong kế hoạch hiện tại.
- Baseline, Feature Engineering, Hyperparameter Tuning và Ensemble đều thuộc phần phát triển/chọn mô hình trước test cuối. Nếu test đã dùng để điều chỉnh hướng đi, không coi nó là đánh giá cuối độc lập cho các thử nghiệm tiếp theo.
- Chạy cục bộ, không tự thêm website/API/GPU. Phụ thuộc mới phải được duyệt; không đưa dữ liệu nhạy cảm vào output, tài liệu hoặc Git.
- Không tự gán ngày hoàn thành các bước sau collect hoặc hạn nộp chính thức; không ghi kết quả chưa đo.

## 5. Architecture và tổ chức code

```text
Collect Kaggle/nguồn ngoài → Thống nhất schema, nguồn và nhãn
 ↓
Kiểm tra đầu vào và trùng/nhóm
 ↓
Split 70/15/15
 ├─ Train → EDA → Kết luận hướng xử lý và đề xuất đặc trưng
 │                    ↓
 │          Preprocessing → Đặc trưng ban đầu → Baseline NB/LR/SVM
 │                    ↓
 │          Thử đặc trưng → Tuning → Ensemble (fit trên train)
 ├─ Validation → Cùng quy trình đã fit → So sánh từng thử nghiệm/chốt phương án
 └─ Test → Quy trình đã chốt → Đánh giá cuối sau toàn bộ thử nghiệm

Email mới → Cùng preprocessing + vectorizer/model đã fit → Dự đoán
```

Theo [note.md](../note.md), tách các heading xử lý chính của [notebook](../notebook/classifying_spam_email.ipynb) thành script/module Python; notebook import/gọi hàm, hiển thị kết quả và phần giải thích ngắn. Phần mô tả/kết luận dài đặt trong tài liệu Markdown liên quan và dẫn link từ notebook. Không tạo file Python chỉ cho một heading văn bản.

Các module dự kiến theo trách nhiệm: collect/load dữ liệu, split, EDA, preprocessing, features, ba mô hình, evaluation và prediction. Đây là thiết kế, không khẳng định các file đã được tạo. Không đọc dữ liệu hoặc train ngay khi import module.

Mô hình cuối đóng gói toàn bộ preprocessing cần thiết, vectorizer và classifier trong sklearn Pipeline, lưu/load bằng joblib. Chỉ load artifact tin cậy. Email mới không fit lại; đầu vào sai kiểu/rỗng trước hoặc sau làm sạch phải báo lỗi rõ.

Báo riêng metric validation/test: accuracy, precision, recall, F1 spam (pos_label=1), confusion matrix theo nhãn [0, 1]. Nếu không có dự đoán spam, dùng zero_division=0 khi tính precision/F1 và giải thích.

## 6. Phân công và bàn giao

| Phần việc                                                 | Người phụ trách             | Đầu ra bàn giao                                                                                                                                                                                                                        |
| ----------------------------------------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Collect → Kiểm tra đầu vào → Split → EDA trên train | **TV1 — Thái Nguyễn**  | Nguồn dữ liệu, schema/nhãn thống nhất, thống kê kiểm tra đầu vào, ba tập 70/15/15 cố định, EDA train và kết luận hướng preprocessing/đề xuất đặc trưng. **Không phụ trách triển khai preprocessing** |
| Preprocessing & Features                                    | **TV4 — Huỳnh Hương** | Nhận tập chia/kết luận EDA từ TV1; triển khai xử lý dùng chung, kiểm tra trùng chéo/rỗng; tạo TF-IDF ban đầu và thử đặc trưng, chỉ fit trên train                                                                  |
| Model 1 — Naive Bayes                                      | TV2 — Thế Anh                 | Train baseline MultinomialNB, tuning alpha, đánh giá validation và phối hợp ensemble                                                                                                                                                |
| Model 2 — Logistic Regression                              | TV3 — Minh Quân               | Train baseline LogisticRegression, tuning C, đánh giá validation và phối hợp ensemble                                                                                                                                               |
| Model 3 — SVM & Chốt model                                | TV5 — Long                     | Train baseline LinearSVC, tuning C, phối hợp ensemble; tổng hợp thử nghiệm và chốt phương án đơn/ensemble bằng validation                                                                                                   |
| Final Evaluation                                            | TV6 — Kha Bình                | Đánh giá cuối mô hình đã chốt trên test, confusion matrix, phân tích lỗi và giới hạn                                                                                                                                      |
| Deployment & Integration                                    | TV7 — Quyền Anh               | Lưu/load Pipeline bằng joblib, dự đoán mới, tích hợp script/notebook, tổng hợp báo cáo và hướng dẫn chạy                                                                                                                 |

### Phát triển và lựa chọn mô hình — gồm Additional Considerations

Thực hiện trong cùng một phần công việc, theo thứ tự sau. Mỗi bước ghi cấu hình và kết quả validation riêng; giữ cố định tập chia, tránh thay mọi thứ cùng lúc.

| Bước                | Thực hiện                                                                                                                                    | Phụ trách                                                                  | Kết quả cần ghi                                                   |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| Baseline              | TF-IDF ban đầu + ba mô hình NB/LR/SVM với cấu hình cơ bản                                                                             | TV4 cung cấp đặc trưng; TV2, TV3, TV5 train                              | Metric validation của ba mô hình làm mốc so sánh               |
| Feature Engineering   | Thử cách biểu diễn phù hợp kết luận EDA; giữ nguyên cấu hình mô hình để đánh giá ảnh hưởng của đặc trưng             | TV4 chủ trì; TV1 hỗ trợ bằng kết luận EDA; nhóm mô hình chạy thử | Cấu hình đặc trưng, metric và thay đổi so với baseline      |
| Hyperparameter Tuning | Tuning alpha của NB, C của LR/SVM trên biểu diễn đã chọn                                                                               | TV2, TV3, TV5 theo mô hình phụ trách                                     | Tham số đã thử, kết quả validation và cấu hình được giữ |
| Ensemble Methods      | Thử VotingClassifier với các mô hình đã phát triển; LinearSVC không có predict_proba nên dùng hard voting trong phương án này | TV2, TV3, TV5                                                                | Metric ensemble so với mô hình đơn tốt nhất                   |
| Chốt phương án    | Chọn mô hình đơn hoặc ensemble bằng validation, ghi lý do và cấu hình đầy đủ                                                    | TV5 tổng hợp; TV4 và nhóm mô hình phối hợp                           | Một phương án cuối để TV6 đánh giá test                    |

Cross-validation phải fit preprocessing/đặc trưng trong từng fold train. Không cần tự triển khai thêm toàn bộ Random Forest/Boosting; ensemble không mặc định tốt hơn mô hình đơn. TV6 dùng cùng cách tính metric để hỗ trợ kiểm tra bảng so sánh, không dùng test chọn phương án.

### Phối hợp

- TV1 bàn giao tập chia và EDA trước preprocessing của TV4; TV4 bàn giao đặc trưng cho TV2/TV3/TV5 dùng chung.
- Trong giai đoạn collect, cả nhóm có thể hỗ trợ tìm nguồn và rà soát định dạng; TV1 tổng hợp. Người khác chuẩn bị module/khung báo cáo, không ghi kết quả chưa chạy.
- Mỗi người viết phần báo cáo của mình; TV7 tổng hợp, không làm thay toàn bộ.
- Làm trên nhánh riêng, commit cụ thể; bàn giao input/output, cách chạy và bằng chứng kiểm tra. Ghép code theo module, hạn chế cùng sửa một phần notebook.
- Một người khác chạy lại toàn luồng từ kernel sạch trước bàn giao cuối.

## 7. Milestones và nghiệm thu

| Mốc                                       | Điều kiện hoàn thành                                                                                                                     | Phụ thuộc      | Phụ trách                                  |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- | -------------------------------------------- |
| M1 — Collect hoàn tất                   | Đủ file nguồn dự kiến, danh sách nguồn, schema/nhãn và vấn đề chưa xác minh; chưa đồng nghĩa đã preprocess                | Nguồn dữ liệu | TV1 tổng hợp, cả nhóm hỗ trợ           |
| M2 — Split và EDA                        | Đầu vào đủ điều kiện, ba tập 70/15/15, EDA trên train, kết luận hướng xử lý và đề xuất đặc trưng                       | M1               | TV1                                          |
| M3 — Preprocessing và features ban đầu | Quy trình dùng chung, không trùng chéo, thống kê xử lý, TF-IDF ban đầu chỉ fit trên train                                        | M2               | TV4                                          |
| M4 — Phát triển & Chọn mô hình       | Có baseline ba mô hình, kết quả Feature Engineering/tuning/ensemble, bảng so sánh validation và một phương án cuối được chốt | M3               | TV4 phối hợp TV2, TV3, TV5; TV5 tổng hợp |
| M5 — Đánh giá cuối                    | Đủ metric test và phân tích lỗi, không chọn lại mô hình theo test                                                                  | M4               | TV6                                          |
| M6 — Bàn giao                            | Lưu/load Pipeline, dự đoán mới, notebook gọi module chạy được và báo cáo thống nhất                                            | M5               | TV7 và cả nhóm                            |

Hạn collect là **hết thứ Năm 24/12/2026** theo [timeline](TIMELINE.md). Lịch các mốc sau chưa chốt; không tự đánh dấu mốc nào đã hoàn thành.

### Checklist

- [ ] Dữ liệu gốc không đổi; có nguồn và thống kê kiểm tra đầu vào.
- [ ] Split trước EDA chi tiết/preprocessing; tập chia được cố định và không trùng nội dung giữa các tập.
- [ ] EDA chủ yếu trên train, có kết luận phương pháp và đề xuất đặc trưng.
- [ ] Preprocessing dùng chung cho ba tập; mọi bước học/TF-IDF chỉ fit trên train.
- [ ] Có kiểm tra trùng chéo/rỗng sau preprocessing và xử lý minh bạch.
- [ ] Trong mỗi cấu hình đặc trưng, ba mô hình dùng cùng đầu vào/cách đánh giá; có bảng kết quả baseline, đặc trưng, tuning và ensemble riêng.
- [ ] Chốt mô hình đơn hoặc ensemble bằng validation trước khi đánh giá test cuối.
- [ ] Có kiểm tra đầu vào dự đoán lỗi, load Pipeline tin cậy và chạy lại từ kernel sạch.
- [ ] Script thực hiện xử lý; notebook gọi và trình bày, Markdown ghi kết luận; báo cáo dùng kết quả thực tế.

## 8. Risks

| Rủi ro                                                                | Cách xử lý                                                                                                                      |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Dữ liệu mới sai nhãn/khác ngôn ngữ hoặc không phù hợp email | Kiểm tra nguồn, schema và ý nghĩa nhãn; không gộp chỉ để ép tỷ lệ 50/50                                              |
| Bản trùng từ nhiều nguồn lọt vào nhiều tập                    | Kiểm tra khóa trùng/nhóm trước split, kiểm tra lại sau preprocessing                                                       |
| EDA/preprocessing học từ toàn bộ dữ liệu                         | Split trước, EDA train, chỉ fit trên train; không dùng test chọn phương pháp                                             |
| Nội dung thành rỗng hoặc mất tín hiệu do làm sạch             | Ghi thống kê từng tập, giữ lý do xử lý từ train và kiểm tra đặc trưng trước khi xóa dấu câu                     |
| TV1 thành nút cổ chai                                               | Nhóm hỗ trợ collect; bàn giao rõ nguồn và schema; TV1 không ôm triển khai preprocessing                                  |
| Dữ liệu chưa đủ trước hạn collect                              | Báo phần thiếu trước hết 24/12, chốt nguồn đã có và vấn đề còn mở; không tự lấy nhãn dự đoán làm thật    |
| Test bị dùng để cải tiến đặc trưng/tuning/ensemble            | Giữ test đến khi chốt toàn bộ thử nghiệm; nếu đã dùng để lựa chọn thì cần bộ đánh giá cuối độc lập khác |
| Xung đột module/notebook hoặc không chạy lại được             | Nhánh/commit rõ, kiểm tra sau tích hợp, ghi môi trường và nhờ người khác chạy lại                                   |

Tài liệu cập nhật thiết kế theo note; chưa sửa script/notebook, chạy mô hình hoặc xác minh quyền sử dụng của dữ liệu mới.
