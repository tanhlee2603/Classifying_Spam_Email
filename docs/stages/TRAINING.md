# Theo dõi huấn luyện và thời gian dự đoán

Áp dụng chung cho Naive Bayes, Logistic Regression và SVM tuyến tính from scratch theo [pipeline](../PIPELINE.md). Module [src/training.py](../../src/training.py) chỉ ghi thí nghiệm, tính metric và đo thời gian; không chứa thuật toán mô hình. [LR](../algorithm/LOGISTIC_REGRESSION.md) và [SVM](../algorithm/SVM.md) đã nối callback/history trong notebook; NB chờ triển khai.

## 1. Tổ chức đầu ra

Mỗi lần thử tạo một thư mục riêng trong `reports/history/`, tên gồm thời gian UTC và tên mô hình, không ghi đè lần trước.

Chỉ dùng kết quả `completed` để so sánh. Lần chạy dừng giữa chừng giữ history và được đánh dấu `interrupted`; không coi đó là một lịch thực nghiệm hoàn tất hoặc dùng thay kết quả đã kiểm chứng.

| File | Nội dung |
| --- | --- |
| `config.json` | Model, tham số, seed, cấu hình đặc trưng và phiên bản dữ liệu/checksum |
| `environment.json` | Python, hệ điều hành, phiên bản thư viện |
| `history.csv` | LR/SVM: epoch, train loss, validation F1 nếu theo dõi, thời gian tích lũy |
| `summary.json` | Trạng thái, metric validation, confusion matrix `[0, 1]`, thời gian train/dự đoán và tổng thời gian chạy |
| `training.log` | Bắt đầu/kết thúc, tóm tắt epoch, lỗi và traceback nếu có |

Naive Bayes không có epoch nên không cần `history.csv`. Không tạo loss giả cho NB. Loss của LR/SVM phải ghi rõ có gồm L2 hay không và cách chuẩn hóa; không so trực tiếp độ lớn loss giữa hai thuật toán.

Chỉ lưu số liệu tổng hợp, không lưu text email hoặc toàn bộ ma trận TF-IDF vào log. Khi chia sẻ log lỗi, kiểm tra traceback không chứa email nhạy cảm. Context manager ghi `failed` và giữ history đã có khi gặp exception Python; tắt kernel/tiến trình đột ngột có thể chưa có summary cuối.

## 2. Cách gọi từ notebook tổng

Ví dụ giao diện chung khi đã có model. LR trong notebook gọi runner riêng để so sánh đặc trưng/tuning và lưu cùng cấu trúc này. Các biến `model`, `model_name`, `model_parameters` dưới đây do người phụ trách khởi tạo; không chạy đoạn mẫu khi chưa tạo model.

```python
import time
from src.training import TrainingRun, measure_prediction

assert features_ready and matrices is not None
X_train = matrices["train"]
X_val = matrices["validation"]
y_train = clean_splits["train"]["spam"].to_numpy()
y_val = clean_splits["validation"]["spam"].to_numpy()
assert X_train.shape[0] == len(y_train) and X_val.shape[0] == len(y_val)

config = {
    "model": model_name,  # naive_bayes / logistic_regression / linear_svm
    "parameters": model_parameters,  # Giá trị Python có thể ghi JSON.
    "seed": 42,
    "features": {
        "type": "tfidf",
        "ngram_range": list(vectorizer.ngram_range),
        "stop_words": vectorizer.stop_words,
        "columns": X_train.shape[1],
    },
    "data": {
        "audit": manifest,
        "clean_split_rows": {name: len(part) for name, part in clean_splits.items()},
    },
}

with TrainingRun(config) as run:
    started = time.perf_counter()
    if model_name == "naive_bayes":
        model.fit(X_train, y_train)
    else:
        model.fit(X_train, y_train, on_epoch=run.log_epoch)
    run.summary["train_time_s"] = time.perf_counter() - started

    y_pred, timing = measure_prediction(model.predict, X_val)
    run.record_validation(y_val, y_pred)
    run.summary["prediction_timing"] = {"model_only": timing}

print(run.directory)
```

LR/SVM cần nhận callback tùy chọn `on_epoch`. Cuối mỗi epoch, gọi `on_epoch(epoch, train_loss)` với epoch bắt đầu từ 1. Nếu đã tính validation F1, có thể truyền thêm `validation_f1`; chỉ theo dõi/chọn epoch bằng validation, không dùng test. Callback chỉ ghi số liệu, không tự thực hiện early stopping hoặc giữ bộ weights tốt nhất.

`train_time_s` đo toàn bộ `fit`, gồm callback và theo dõi validation nếu có; không gồm tạo TF-IDF. `total_time_s` gồm cả các bước đo/ghi trong context. Khi thử đặc trưng khác, cập nhật `features` và lưu cả cấu hình scaler nếu sử dụng.

## 3. Đo thời gian cho đúng

- `measure_prediction` warm-up một lần, sau đó đo 5 lần trên cùng batch và lấy median. Không gồm bước load model hoặc ghi file. Không có ngưỡng tốc độ bắt buộc.
- `model_only`: đầu vào là ma trận TF-IDF đã có; chỉ đo `predict`.
- `end_to_end`: đầu vào là text, đo cleaning → vectorizer transform → model predict. Dùng cùng quy trình đã chốt; không fit lại. Nếu so hai cách đo, dùng cùng tập email và cùng batch size.
- `median_batch_s` là thời gian cả batch. `amortized_per_email_ms` là thời gian batch chia số email, không phải độ trễ một yêu cầu đơn lẻ. Muốn đo từng email, dùng batch size 1 và ghi rõ điều kiện đo.
- So tốc độ trên cùng máy/môi trường, batch size và số lần lặp. Không dùng thời gian có tính tải dataset/khởi tạo notebook để so với thời gian chỉ predict.

Ví dụ bổ sung phép đo toàn luồng cho cấu hình TF-IDF cơ bản, đặt trong cùng context ở trên:

```python
from src.preprocessing import clean_new_email

def predict_email_batch(texts):
    cleaned = [clean_new_email(text) for text in texts]
    return model.predict(vectorizer.transform(cleaned))

_, timing = measure_prediction(
    predict_email_batch, clean_splits["validation"]["text"].tolist(),
)
run.summary["prediction_timing"]["end_to_end"] = timing
```

## 4. Biểu đồ và so sánh

Notebook đọc `history.csv` để vẽ train loss theo epoch; thêm validation F1 trên biểu đồ riêng nếu có. Khi chốt một lần thử, ghi `run_id` (tên thư mục), cấu hình và metric từ `summary.json` vào bảng so sánh của nhóm; không chỉ chọn kết quả từ output notebook cũ.

Không log từng phép cập nhật weights, không thêm TensorBoard/MLflow cho phạm vi hiện tại. Không log/test trên tập test trong giai đoạn train/tuning. Phần đánh giá test cuối được ghi riêng sau khi chốt phương án. Chỉ đưa các thí nghiệm cần bàn giao vào Git; chưa tạo số liệu mẫu trong `reports/history/` để tránh nhầm với kết quả thật.
