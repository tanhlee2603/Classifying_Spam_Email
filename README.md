## 1. Project overview

Quy tắc làm việc cho thành viên và AI: [agents/AGENTS.md](agents/AGENTS.md).

## 2. Problem statement

## 3. Main features

## 4. System architecture

Xem [thiết kế pipeline nhóm 7 người](doc/PIPELINE.md): mục tiêu, input/output, features, constraints, architecture, modules, milestones và risks. Baseline TF-IDF + Naive Bayes, chia train/validation/test theo tỷ lệ 70/15/15; chưa triển khai code ML theo thiết kế này.

Lịch làm việc và các mốc bàn giao: [timeline nhóm](doc/TIMELINE.md).

## 5. Folder structure

- [src/data.py](src/data.py): đọc CSV và xóa dòng trùng, được notebook gọi lại.
- [Notebook](classifying_spam_email.ipynb): EDA, gọi hàm xử lý và trình bày kết quả.
- [tests/test_data.py](tests/test_data.py): kiểm tra đọc dữ liệu và xử lý trùng.

Các phần model và evaluation sẽ thêm vào src khi nhóm triển khai, chưa có trong lần chuyển này.

## 6. Installation / Run / Test

Từ thư mục gốc dự án, cài phụ thuộc bằng `python -m pip install -r requirements.txt`, mở notebook trong môi trường Jupyter hiện có và chạy từ đầu.

Chạy kiểm tra: `python -m unittest discover -s tests -v`.

## 7. Example input-output

## 8. Results

## 9. Limitations

## 10. Future improvements
