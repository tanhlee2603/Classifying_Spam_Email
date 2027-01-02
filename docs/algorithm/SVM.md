# Linear SVM từ main

Đã tích hợp phần SVM từ PR #8 (`b634d54`, merge `9f803cd`) vào [notebook tổng](../../notebook/classifying_spam_email.ipynb), giữ nguyên phần LR đang phát triển.

## Thuật toán và giao diện

[src/svm.py](../../src/svm.py) tự viết hinge loss và mini-batch subgradient descent; không gọi classifier hoặc optimizer có sẵn. Nhãn API là `0/1`, nội bộ chuyển sang `-1/+1`.

```text
lambda = 1 / (C * n_train)
loss = lambda/2 * sum(w*w) + mean(max(0, 1 - y*(X@w+b)))
learning_rate(epoch) = lr / sqrt(epoch)
```

Bias không regularize. Tại margin bằng 1, chọn subgradient của hinge bằng 0. Ma trận giữ dạng thưa; gradient và weights là vector dense.

`LinearSVMModel(C=1, lr=10, epochs=50)` cung cấp `fit(X, y, on_epoch=None)`, `decision_function(X)` và `predict(X)`. Callback nhận `(epoch, train_loss)`, có thể gọi predict để ghi validation F1 như LR. SVM không trả xác suất; score `>= 0` dự đoán spam.

## Phần tích hợp

- Giữ `train`, `loss_grad`, `check_loss_gradient` và đường import `src.svm` của bản gốc.
- Bổ sung kiểm tra tham số, nhãn/shape/giá trị hữu hạn và trạng thái đã fit; sửa gradient check để hỗ trợ bộ thử có ít hơn 100 đặc trưng.
- Các entrypoint chỉ đọc train/validation, xác định đường dẫn theo root project. `final_svm` kiểm tra checksum CLI và trùng chéo trước train.
- `run_final_svm` dùng chung trong notebook và CLI; lưu history, config, gradient error, metric, timing, model và hai biểu đồ trong `reports/history/`.

## Cách chạy

```powershell
python -X utf8 -m src.final_svm
python -X utf8 -m unittest discover -s tests -v
```

Notebook chạy cấu hình nhận từ main: `C=1`, `lr=10`, `50` epoch, batch `64`, seed `42`, TF-IDF unigram. Đây là lần kiểm chứng cấu hình đó, không phải tuyên bố đã chạy lại toàn bộ tuning hoặc chốt model cuối toàn nhóm.

`src.run_svm` và `src.svm` vẫn giữ các lịch tìm kiếm riêng của bản gốc; notebook không tự chạy thêm các lịch này. Ensemble thử nghiệm giữa nhiều cấu hình SVM trong CLI gốc không thay thế ensemble NB/LR/SVM theo pipeline nhóm.

## So sánh trong notebook

Bảng có LR baseline và SVM trên unigram, cùng thêm LR được chọn với đặc trưng bổ sung. LR đã có lịch thử riêng 14 cấu hình; SVM kiểm chứng cấu hình được nhận. Ghi rõ khác biệt này khi diễn giải kết quả; chưa đánh giá test hoặc chốt phương án toàn nhóm khi NB/ensemble chưa hoàn thành.

## Kết quả kiểm chứng tích hợp

Run [20270102T083405474213Z_linear_svm](../../reports/history/20270102T083405474213Z_linear_svm/summary.json): accuracy `0.993573`, precision spam `0.981395`, recall spam `0.995283`, F1 spam `0.988290` trên 1.556 email validation. Confusion matrix `[ham, spam]`: `[[1124, 8], [2, 422]]`; sai số tương đối gradient khoảng `7.3e-9`.

Đã kiểm tra 33 test và chạy luồng dữ liệu → features → SVM cùng bảng so sánh trong kernel sạch. Kết quả LR 14 cấu hình trước đó được giữ nguyên, load lại artifact và xác nhận hash code/đặc trưng/tập chia cùng metric trước khi đối chiếu. Không chạy lại lưới tìm kiếm SVM và không đánh giá test.
