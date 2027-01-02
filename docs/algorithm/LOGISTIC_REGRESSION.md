# Logistic Regression from scratch

Code mô hình: [logistic_regression.py](../../src/models/logistic_regression.py). Lịch thực nghiệm: [run_logistic_regression.py](../../src/run_logistic_regression.py). Kết quả trình bày ở mục 8 của [notebook tổng](../../notebook/classifying_spam_email.ipynb).

## 1. Phạm vi tự cài đặt

Tự viết hàm sigmoid, loss, gradient, mini-batch gradient descent và dự đoán. Không dùng `sklearn.linear_model.LogisticRegression`, optimizer hoặc autograd để train. NumPy/SciPy chỉ thực hiện phép toán và xử lý ma trận thưa; scikit-learn vẫn dùng cho TF-IDF, scaler và metric như [pipeline đã chốt](../PIPELINE.md).

Input là ma trận đặc trưng `(n_samples, n_features)` và nhãn `0` (ham), `1` (spam). Model làm việc trực tiếp với CSR, không chuyển toàn bộ TF-IDF sang dense. Weights và gradient là vector dense có độ dài bằng số đặc trưng.

## 2. Công thức và cập nhật

Với mỗi email: `z = x @ w + b`, xác suất spam `p = sigmoid(z)`. Hàm mục tiêu trên m mẫu:

```text
loss = mean(logaddexp(0, z) - y*z) + l2/2 * sum(w*w)
gradient_w = X.T @ (p-y) / m + l2*w
gradient_b = mean(p-y)
w = w - learning_rate * gradient_w
b = b - learning_rate * gradient_b
```

- Không regularize bias. Loss ghi cuối epoch là loss trên toàn bộ train và có gồm L2; gradient cập nhật dùng mini-batch.
- Khởi tạo weights/bias bằng 0. Mỗi epoch xáo trộn chỉ số train bằng `default_rng(42)`; không sửa ma trận/nhãn đầu vào.
- Sigmoid tính riêng nhánh score âm/dương; BCE dùng `logaddexp` để tránh overflow và log(0).
- Learning rate cố định trong từng lần thử, không scheduler hoặc early stopping. Lấy weights ở epoch cuối; validation F1 giữa các epoch chỉ để theo dõi.
- Score `>= 0` tương ứng xác suất spam `>= 0.5`, dự đoán nhãn `1`. Ngưỡng cố định, không tuning theo test.

## 3. Giao diện

```python
from src.models.logistic_regression import LogisticRegressionScratch

model = LogisticRegressionScratch(
    learning_rate=1.0, epochs=200, batch_size=128,
    l2=0.0001, random_state=42,
)
model.fit(X_train, y_train, on_epoch=callback)  # callback(epoch, train_loss), có thể bỏ qua.
scores = model.decision_function(X_validation)
probabilities = model.predict_proba(X_validation)  # Hai cột theo thứ tự [ham, spam].
labels = model.predict(X_validation)
```

Train yêu cầu đủ hai lớp, shape khớp và giá trị hữu hạn. Predict trước khi fit thành công, sai số cột hoặc dữ liệu rỗng/sai kiểu sẽ báo lỗi. Fit lại khởi tạo lại weights, không tiếp tục từ lần trước.

## 4. Lịch thực nghiệm

Baseline: learning rate `1.0`, `200` epoch, batch size `128`, L2 `0.0001`, seed `42`.

| Bước | Cách làm |
| --- | --- |
| Baseline | TF-IDF unigram + cấu hình trên |
| Feature Engineering | Giữ nguyên cấu hình model, so sánh unigram, unigram–bigram, unigram + số !/$/tỷ lệ chữ hoa/độ dài |
| Tuning | Trên biểu diễn được chọn, thử learning rate `{0.1, 1.0}`, L2 `{0, 0.0001, 0.001}`, epoch `{100, 200}` |
| Chọn LR | F1 spam validation, rồi precision, ít cột hơn, ít epoch hơn, thứ tự thử cố định |

Tổng cộng 14 lần train: 3 lần so sánh biểu diễn và 11 cấu hình tuning mới. Cấu hình baseline trùng lưới được giữ lại, không train lần nữa. Cách chọn theo từng giai đoạn không phải tìm kiếm toàn bộ tích đặc trưng × tham số.

Vectorizer/scaler chỉ fit trên train, dùng nhãn tương ứng trong `clean_splits`. Runner chỉ lấy train/validation; không truy cập hoặc dự đoán test. Chuỗi bước cố định trước khi chạy; không nới lưới thử dựa vào test hoặc chọn riêng một seed có điểm cao.

## 5. Cách chạy và đầu ra

Chạy notebook từ kernel sạch, hoặc từ root project:

```powershell
python -X utf8 -m src.run_logistic_regression
python -X utf8 -m unittest discover -s tests -v
```

CLI kiểm tra checksum train/validation với audit trước khi preprocessing. Nếu không khớp, chạy lại phần chuẩn bị dữ liệu, không bỏ kiểm tra để train tiếp. Notebook dùng dữ liệu vừa chuẩn bị trong bộ nhớ.

Mỗi lịch thử có thư mục riêng trong `reports/history/<timestamp>_logistic_regression/`:

- `runs/`: 14 thư mục thí nghiệm, gồm config, source checksum, môi trường, history, validation metric, timing và log lỗi.
- `comparison.csv`, `selection.json`: kết quả chưa làm tròn, cấu hình và run ID đã chọn.
- `figures/`: learning curves của LR được chọn, confusion matrix validation, so sánh đặc trưng khi giữ tham số cố định.
- `best_model.joblib`: model, vectorizer, scaler nếu dùng, tên biểu diễn và run ID. Đây là bộ LR bàn giao, chưa phải pipeline cuối toàn nhóm.

Chỉ load artifact tin cậy. Dự đoán text bằng đúng bộ đã lưu:

```python
import joblib
from src.run_logistic_regression import predict_texts

artifact = joblib.load(path_to_best_model)
labels = predict_texts(artifact, ["Subject: Project meeting tomorrow"])
```

## 6. Đọc kết quả và giới hạn

Learning curves cho biết train loss và validation F1 theo epoch; không đòi hỏi loss giảm đều ở từng epoch vì cập nhật theo mini-batch. Không so trực tiếp độ lớn loss giữa những cấu hình L2 khác nhau để chọn model.

Metric gồm accuracy, precision, recall, F1 spam và confusion matrix thứ tự `[0, 1]`. Thời gian train có gồm callback validation/log. Timing predict warm-up một lần, median năm lần trên cùng batch validation: `model_only` chỉ model, `end_to_end` gồm cleaning/TF-IDF/scaler/model. Thời gian batch chia số email là chi phí bình quân, không phải độ trễ từng yêu cầu đơn. Xem [quy ước history](../stages/TRAINING.md).

Validation được dùng nhiều lần để chọn biểu diễn/tham số nên kết quả chưa thay thế đánh giá cuối độc lập. Dữ liệu có dấu hiệu lệch nguồn Enron; chưa kết luận hiệu quả trên email ngoài thực tế. NB, SVM, ensemble, test cuối và LaTeX không nằm trong lần triển khai LR này.

## 7. Kết quả lần kiểm chứng

Lịch chạy: [20270101T191109053716Z_logistic_regression](../../reports/history/20270101T191109053716Z_logistic_regression/selection.json). Đã hoàn thành 14 cấu hình, chạy notebook từ kernel sạch và load lại artifact trong một phiên Python khác để tái tạo metric validation. CSV gốc và các tập chia giữ nguyên checksum.

| Cấu hình | Accuracy | Precision spam | Recall spam | F1 spam |
| --- | ---: | ---: | ---: | ---: |
| Baseline unigram | 0.9891 | 0.9744 | 0.9858 | 0.9801 |
| LR được chọn: unigram + đặc trưng TV4 | 0.9910 | 0.9767 | 0.9906 | 0.9836 |

Cấu hình chọn: learning rate `1.0`, L2 `0`, `200` epoch, batch size `128`, seed `42`; 58.994 cột, 7.261 train và 1.556 validation. Confusion matrix validation `[ham, spam]`: `[[1122, 10], [4, 420]]`. L2 bằng 0 là kết quả lựa chọn trong lưới đã chốt, không phải bỏ hỗ trợ regularization khỏi thuật toán.

Bigram đạt F1 `0.9653` và mất khoảng 276 giây train, thấp/chậm hơn unigram trong thiết lập này. Biểu diễn bổ sung đạt `0.9824` trước tuning, sau tuning đạt `0.9836`. Không kết luận bigram kém trong mọi thiết lập vì lưới tuning chỉ chạy trên biểu diễn được chọn ở giai đoạn trước.

Model chọn train khoảng 15,52 giây; median model predict khoảng 0,00028 giây/batch và toàn luồng khoảng 0,480 giây/batch 1.556 email trên máy kiểm chứng. Đây là thời gian đo trong lần chạy này, không phải cam kết tốc độ cho máy khác. Xem [toàn bộ cấu hình](../../reports/history/20270101T191109053716Z_logistic_regression/comparison.csv) và history riêng từng run; chưa đánh giá test.
