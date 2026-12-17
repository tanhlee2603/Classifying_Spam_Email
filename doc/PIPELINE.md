# Pipeline phân loại email spam — nhóm 7 người

Kế hoạch theo [đề bài](ML%20project_%20Classifying%20Spam%20Emails.pdf) và [quy tắc dự án](../agents/AGENTS.md). Tài liệu mô tả thiết kế để nhóm thực hiện; không phải kết quả đã chạy. TV1–TV7 là vị trí tạm, chưa gắn tên thành viên. Lịch và checkpoint đề xuất nằm trong [timeline](TIMELINE.md); chưa xác nhận hạn nộp chính thức.

## 1. Mục tiêu

Xây dựng quy trình phân loại nội dung email thành **spam (1)** hoặc **không spam (0)**, phù hợp bài tập môn học và nhóm đa số mới học.

Đầu ra cần đạt:

- Dữ liệu được kiểm tra và xử lý có thống kê, giữ nguyên bản gốc.
- Baseline TF-IDF + Multinomial Naive Bayes chạy lại được.
- Tách train/validation/test theo tỷ lệ **70% / 15% / 15%**, không rò rỉ dữ liệu.
- Có đánh giá, phân tích lỗi, ví dụ dự đoán email mới và báo cáo.
- Mỗi người có đầu ra cụ thể, hiểu và giải thích được phần mình phụ trách.

Không đặt trước ngưỡng accuracy/F1 khi chưa có thực nghiệm hoặc yêu cầu giảng viên.

## 2. Input và output

| Công đoạn | Input | Output |
| --- | --- | --- |
| Đọc dữ liệu | [CSV gốc](../dataset/emails.csv) có cột text, spam | Bảng dữ liệu và thông tin schema |
| EDA | Dữ liệu gốc | Thống kê nhãn, thiếu, trùng, độ dài văn bản và biểu đồ cần thiết |
| Kiểm tra và làm sạch | Nội dung email và nhãn | Dữ liệu hợp lệ, văn bản đã làm sạch, thống kê dòng bị loại |
| Chia tập | Dữ liệu sau xử lý thiếu, trùng và nhãn mâu thuẫn | Ba tập train/validation/test, gồm văn bản và nhãn tương ứng |
| TF-IDF | Văn bản ba tập | Vectorizer đã fit trên train và ba ma trận đặc trưng thưa có cùng số cột |
| Huấn luyện | Đặc trưng và nhãn train | Mô hình Naive Bayes đã fit |
| Validation | Mô hình và đặc trưng validation | Dự đoán, metric validation và cấu hình được chốt |
| Kiểm thử cuối | Cấu hình đã chốt và tập test | Metric test, confusion matrix và phân tích lỗi |
| Dự đoán mới | Một chuỗi nội dung email | Nhãn 0/1 và diễn giải; lỗi rõ nếu đầu vào không hợp lệ |

Các đối tượng trung gian được giữ trong bộ nhớ notebook. Chưa bắt buộc xuất CSV đã xử lý hoặc lưu model xuống file. Mọi số lượng và kết quả trong báo cáo phải lấy từ lần chạy thực tế.

## 3. Features

### Chức năng chính

- Khám phá chất lượng và phân bố dữ liệu.
- Kiểm tra nhãn, nội dung thiếu/rỗng, trùng và nhãn mâu thuẫn.
- Làm sạch văn bản bằng cùng một quy trình.
- Chia dữ liệu phân tầng, tái lập được.
- Huấn luyện và đánh giá baseline trên validation, sau đó đánh giá test cuối.
- Phân tích false positive (email thường bị báo spam) và false negative (spam bị bỏ sót).
- Phân loại email mới bằng các đối tượng đã fit.

### Đặc trưng cho mô hình

- Dùng TF-IDF từ nội dung `text`; nhãn đích là `spam`.
- Baseline dùng `TfidfVectorizer()` và `MultinomialNB()` mặc định.
- Không dùng nhãn `spam` làm đặc trưng đầu vào.
- Chưa thêm đặc trưng người gửi, tiêu đề riêng hoặc người nhận vì schema hiện chỉ có `text` và `spam`.

## 4. Constraints

### Dữ liệu và tiền xử lý

- Giữ nguyên CSV gốc, xử lý trên dữ liệu đã nạp. Nhãn `0` là không spam, `1` là spam.
- EDA mô tả dữ liệu và phát hiện vấn đề chất lượng; không dùng điểm hoặc lỗi trên test để điều chỉnh mô hình.
- Loại và thống kê dòng thiếu/rỗng, sai kiểu văn bản hoặc nhãn ngoài 0/1; không tự gán nhãn.
- Làm sạch tối thiểu bằng một hàm dùng chung: bỏ thẻ HTML, chuyển chữ thường, chuẩn hóa khoảng trắng. Loại và thống kê nội dung rỗng sau làm sạch.
- Xử lý trùng trước khi chia tập, theo nội dung đã làm sạch: cùng nhãn giữ một bản; có nhãn mâu thuẫn loại cả nhóm và báo số lượng.

### Chia tập và học từ dữ liệu

- Tỷ lệ 70/15/15 tính trên dữ liệu hợp lệ sau xử lý, không phải số dòng CSV ban đầu.
- Dùng `train_test_split` hai lần: lần đầu `test_size=0.30`; lần sau `test_size=0.50` trên phần 30% còn lại.
- Cả hai lần dùng `random_state=42` và `stratify` theo nhãn của phần đang chia. Ghi số dòng và tỷ lệ nhãn thực tế do có làm tròn.
- Kiểm tra không trùng nội dung giữa bất kỳ hai tập nào.
- TF-IDF chỉ `fit_transform` trên train; validation, test và email mới chỉ `transform`. Giữ ma trận dạng thưa, không chuyển toàn bộ sang dạng đặc không cần thiết.
- Baseline chưa tuning hoặc so sánh thêm mô hình. Nếu mở rộng được duyệt, chọn cấu hình bằng validation hoặc cross-validation trên train; mọi bước học từ dữ liệu phải được fit trong phần huấn luyện tương ứng.
- Giữ test riêng đến khi cấu hình đã chốt; không sửa mô hình theo điểm test và không tự huấn luyện lại trên train + validation trong baseline này.

### Phạm vi thực hiện

- Chạy cục bộ, chưa thêm website, API, deep learning, GPU hoặc checkpoint huấn luyện dài.
- Không thêm phụ thuộc chỉ để đáp ứng cấu trúc mẫu; phụ thuộc mới phải được duyệt và ghi vào requirements.txt.
- Không ghi thông tin nhạy cảm, đóng góp giả hoặc kết quả chưa đo.
- Không tự điền tên người phụ trách, ngày hoàn thành hoặc hạn nộp chưa được xác nhận.
- Nguồn Kaggle do thành viên cung cấp; chưa đối chiếu CSV hoặc xác minh giấy phép trong lần lập pipeline này.

## 5. Architecture

Kiến trúc là một luồng xử lý cục bộ với hai nhánh huấn luyện/đánh giá và dự đoán mới:

```text
CSV
 ↓
Kiểm tra → Làm sạch → Xử lý trùng
 ↓
Chia 70/15/15
 ├─ Train → Fit TF-IDF → Train Naive Bayes
 ├─ Validation → Transform bằng TF-IDF đã fit → Đánh giá và chốt cấu hình
 └─ Test → Transform bằng TF-IDF đã fit → Đánh giá cuối sau khi chốt

Email mới
 ↓
Kiểm tra đầu vào → Cùng hàm làm sạch
 ↓
Vectorizer đã fit → Mô hình đã fit → Nhãn và diễn giải
```

Dùng [notebook hiện có](../classifying_spam_email.ipynb) làm điểm chạy và trình bày: giữ EDA, biểu đồ, lời giải thích và lệnh gọi hàm. Logic xử lý dùng lại được đặt trong src để nhóm làm việc trên từng phần.

- [src/data.py](../src/data.py) hiện có đọc CSV và xóa dòng trùng nguyên bản; TV2–TV3 sẽ bổ sung kiểm tra chất lượng và làm sạch. Xóa dòng trùng hiện tại chưa thay thế quy trình xử lý trùng sau chuẩn hóa và nhãn mâu thuẫn trong kế hoạch.
- src/model.py dự kiến chứa chia tập, TF-IDF, huấn luyện và dự đoán; TV4–TV5 phối hợp TV7. File này chưa được triển khai.
- src/evaluation.py dự kiến chứa metric và confusion matrix, do TV6 phụ trách. File này chưa được triển khai.

Không tạo một file cho từng thành viên. Thống nhất input/output giữa các hàm trước khi triển khai; không chạy đọc dữ liệu hoặc huấn luyện ngay khi import module.

Các kết quả validation/test phải được ghi riêng: accuracy, precision, recall, F1 cho spam (`pos_label=1`) và confusion matrix theo nhãn `[0, 1]`. Nếu không có dự đoán spam, dùng `zero_division=0` khi tính precision/F1 và giải thích trường hợp này.

Dự đoán mới nhận một chuỗi, trả nhãn 0/1 và diễn giải không spam/spam. Kiểm tra sai kiểu, rỗng trước/sau làm sạch; không fit lại vectorizer hoặc mô hình.

## 6. Modules và phân công

| Module | Người phụ trách | Trách nhiệm và đầu ra bàn giao |
| --- | --- | --- |
| Data & EDA | TV1 | Đọc dữ liệu, mô tả nguồn/schema, thống kê và biểu đồ cần thiết |
| Data Quality | TV2 | Kiểm tra nhãn, thiếu, trùng; dữ liệu hợp lệ và số dòng bị loại |
| Text Preprocessing | TV3 | Hàm làm sạch dùng chung, ví dụ trước/sau, kiểm tra nhỏ; phối hợp TV2 xử lý trùng sau chuẩn hóa |
| Split & Features | TV4 | Ba tập 70/15/15, kiểm tra không trùng, vectorizer và ma trận TF-IDF đúng phạm vi |
| Training & Validation | TV5 | Mô hình đã fit, dự đoán và kết quả validation, cấu hình được chốt |
| Evaluation | TV6 | Đánh giá test cuối, confusion matrix, phân tích lỗi và giới hạn |
| Prediction & Integration | TV7 | Dự đoán mới, tích hợp notebook, hướng dẫn chạy và kiểm tra toàn luồng |

### Cách phối hợp

- Mỗi người viết phần báo cáo tương ứng, hiểu và giải thích được code mình phụ trách. TV7 ghép bài, không viết thay toàn bộ báo cáo.
- Một thành viên khác chạy lại độc lập theo README; mỗi người phối hợp kiểm tra phần liền trước hoặc liền sau mình.
- Làm trên nhánh riêng, commit theo công việc với mô tả cụ thể. Bàn giao nêu phần thay đổi, input/output, cách kiểm tra và kết quả thực tế.
- Làm logic trong module src phụ trách, notebook chỉ gọi hàm và trình bày. Chỉ ghép lần lượt các phần notebook đã hoàn thành theo thứ tự pipeline; không ghi đè toàn bộ notebook của nhau. Đọc diff, xử lý conflict trước khi tích hợp.
- TV1–TV2 bắt đầu với dữ liệu thật; TV3 phối hợp xử lý nội dung. Các thành viên sau có thể chuẩn bị hàm, kiểm tra nhỏ và khung báo cáo song song, nhưng chỉ ghi kết quả cuối khi chạy trên dữ liệu thật đã tích hợp.
- Khi yêu cầu thay đổi, cập nhật thống nhất tài liệu và đầu ra bàn giao; không tự mở rộng phạm vi.

## 7. Milestones và nghiệm thu

| Mốc | Điều kiện hoàn thành | Phụ thuộc | Phụ trách chính |
| --- | --- | --- | --- |
| M1 — Hiểu dữ liệu | Có EDA, schema, ý nghĩa nhãn, vấn đề chất lượng và trạng thái xác minh nguồn | CSV | TV1 |
| M2 — Dữ liệu sẵn sàng | Có hàm làm sạch, thống kê dòng loại; không còn nhóm trùng/mâu thuẫn chưa xử lý | M1 | TV2, TV3 |
| M3 — Tập và đặc trưng | Ba tập 70/15/15, không trùng nội dung, TF-IDF chỉ fit trên train | M2 | TV4 |
| M4 — Baseline | Mô hình đã fit, có kết quả validation và ghi rõ cấu hình được chốt | M3 | TV5 |
| M5 — Đánh giá cuối | Đủ metric test, confusion matrix theo nhãn [0, 1] và phân tích lỗi | M4 | TV6 |
| M6 — Bàn giao | Dự đoán mới hoạt động, notebook chạy từ kernel sạch, tài liệu và báo cáo thống nhất | M5 | TV7 và cả nhóm |

Đây là điều kiện hoàn thành dự kiến, chưa đánh dấu mốc nào đã xong. Xem [timeline và checkpoint](TIMELINE.md) để biết lịch bàn giao nội bộ; ngày và trạng thái checkpoint được quản lý tại đó.

### Kiểm tra bắt buộc khi thực hiện

- [ ] CSV gốc không thay đổi; có thống kê dữ liệu trước/sau xử lý.
- [ ] Xử lý rõ nội dung sai kiểu, thiếu, rỗng, chỉ có khoảng trắng hoặc HTML.
- [ ] Kiểm tra nội dung trùng cùng nhãn và nhóm nhãn mâu thuẫn.
- [ ] Không trùng nội dung giữa ba tập; ghi số dòng và tỷ lệ nhãn thực tế.
- [ ] TF-IDF chỉ fit trên train; cấu hình chốt trước khi đánh giá test cuối.
- [ ] Kết quả validation/test riêng, confusion matrix có nhãn rõ; xử lý trường hợp không có dự đoán spam.
- [ ] Ví dụ dự đoán email mới dùng lại đối tượng đã fit; đầu vào lỗi được báo rõ.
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
| Phân công thiếu cân bằng | Mỗi người sở hữu đầu ra kỹ thuật và phần báo cáo; phối hợp kiểm tra chéo |
| Nguồn/giấy phép chưa được xác minh | Ghi đúng nguồn do thành viên cung cấp và trạng thái chưa đối chiếu |
| Không chạy được kiểm chứng | Ghi nguyên nhân và phần chưa kiểm tra; không tuyên bố kết quả thành công |

Tài liệu chốt thiết kế và phân công; lịch đề xuất được quản lý trong [timeline](TIMELINE.md). Đã chuyển đọc CSV và xóa dòng trùng hiện có sang src; các bước ML còn là kế hoạch. Chưa huấn luyện mô hình hoặc xác minh nguồn/giấy phép trong lần chuyển này.
