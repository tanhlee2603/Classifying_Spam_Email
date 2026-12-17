# Timeline nhóm 7 người — 18–24/12/2026

Lịch thực hiện [pipeline phân loại spam](PIPELINE.md), bắt đầu **thứ Sáu 18/12/2026** và chốt nội bộ vào **thứ Năm 24/12/2026**. Đây là lịch đề xuất của nhóm, chưa phải hạn nộp chính thức của giảng viên.

Với khoảng **3–5 giờ/người trong tuần**, tập trung baseline TF-IDF + Naive Bayes, chia train/validation/test 70/15/15, đánh giá và báo cáo. Deadline tính theo đầu ra của giai đoạn, không chia đến từng cell, giờ làm hoặc số commit. TV1–TV7 theo phân công trong pipeline; nhóm cần gắn tên thật.

## 1. Roadmap và deadline

| Thời gian | Giai đoạn | Phụ trách chính | Đầu ra cần có trước mốc tiếp theo |
| --- | --- | --- | --- |
| **T6 — 18/12** | Khởi động và nhận việc | Cả nhóm | Gắn tên cho TV1–TV7, thống nhất cách bàn giao và xác định phần việc mỗi người |
| **T7–CN — 19–20/12** | Hoàn thiện dữ liệu | TV1, TV2, TV3 | EDA, hàm làm sạch, dữ liệu hợp lệ và thống kê thiếu, trùng, nhãn mâu thuẫn |
| **T2–T3 — 21–22/12** | Đặc trưng và baseline | TV4, TV5; TV3 hỗ trợ | Ba tập 70/15/15, TF-IDF chỉ fit trên train, mô hình chạy được và có kết quả validation |
| **T4 — 23/12** | Đánh giá cuối và tích hợp | TV6, TV7; cả nhóm phối hợp | Metric test, confusion matrix, dự đoán email mới và bản báo cáo ghép đầu tiên |
| **T5 — 24/12** | Dự phòng, kiểm tra và chốt | Cả nhóm | Sửa lỗi còn lại, một thành viên khác chạy lại notebook, hoàn thiện README và báo cáo |

Ngày 24/12 là khoảng đệm để sửa lỗi và hoàn thiện bài. Chưa thêm tuning, mô hình khác hoặc giao diện; không bắt đầu tính năng mới trong ngày chốt.

## 2. Checkpoint

Chỉ đặt bốn checkpoint ngắn, không yêu cầu họp hằng ngày hoặc tạo báo cáo riêng. Mỗi lần cập nhật ba ý: **đã có gì — đang vướng gì — cần ai hỗ trợ**.

| Checkpoint | Ngày | Kiểm tra đầu ra | Liên hệ milestone pipeline | Trạng thái |
| --- | --- | --- | --- | --- |
| **CP1 — Dữ liệu sẵn sàng** | 20/12 | Dữ liệu và cách làm sạch đủ rõ để TV4 sử dụng; vướng mắc được ghi kèm cách xử lý | M1, M2 | Chưa xác nhận hoàn thành |
| **CP2 — Baseline chạy được** | 22/12 | Có validation, chia tập đúng, không leakage; chốt cấu hình trước khi dùng test | M3, M4 | Chưa xác nhận hoàn thành |
| **CP3 — Bản hoàn chỉnh đầu tiên** | 23/12 | Luồng chính, dự đoán mới và đánh giá test đã ghép; có danh sách lỗi cần sửa | M5, bản tích hợp cho M6 | Chưa xác nhận hoàn thành |
| **CP4 — Chốt bàn giao** | 24/12 | Notebook chạy từ đầu, báo cáo khớp kết quả, có cách chạy và giới hạn | M6 | Chưa xác nhận hoàn thành |

Mốc chưa đạt phải ghi rõ phần còn thiếu; không đánh dấu hoàn thành để khớp lịch. Chỉ cập nhật trạng thái khi có kết quả thực tế. Điều kiện kỹ thuật chi tiết nằm trong pipeline, không cần chép lại tại đây.

## 3. Phối hợp để tránh chờ nhau

- TV1–TV3 tập trung dữ liệu trước; thống nhất sớm đầu vào/đầu ra để TV4 nối tiếp được.
- TV4 chuẩn bị phần chia tập và TF-IDF từ đầu tuần; TV5 chuẩn bị luồng huấn luyện, TV6 chuẩn bị cách tính metric và bảng báo cáo.
- TV7 chuẩn bị hướng dẫn chạy, khung dự đoán mới và cách tích hợp từ đầu; mỗi người viết phần báo cáo của mình trong khi làm.
- Các phần chuẩn bị có thể làm song song, nhưng kết quả cuối chỉ được ghi sau khi chạy trên dữ liệu thật đã tích hợp.
- Viết logic dùng lại trong src theo phân công của pipeline, notebook gọi hàm và trình bày. Ghép notebook lần lượt, kiểm tra ngay sau mỗi phần; bàn giao bằng nhánh/commit rõ nội dung và ghi ngắn kết quả kiểm tra.
- Một thành viên khác chạy lại notebook theo README trước CP4, không chỉ dựa vào máy của người tích hợp.
- Nếu có nguy cơ trễ, báo ngay khi biết để người liền sau hỗ trợ; không chờ đến checkpoint.

## 4. Khoảng đệm và xử lý rủi ro

| Tình huống | Cách xử lý |
| --- | --- |
| Dữ liệu trễ hoặc còn lỗi | Ưu tiên lỗi ảnh hưởng tính đúng; giảm biểu đồ hoặc trang trí báo cáo trước, giữ kiểm tra chất lượng dữ liệu |
| Baseline chưa chạy vào 22/12 | Cả nhóm hỗ trợ luồng chính, giữ tham số mặc định và bỏ thử nghiệm mở rộng |
| Conflict notebook | Ghép lần lượt, đọc diff và kiểm tra sau mỗi phần; không ghi đè toàn bộ notebook của nhau |
| Thiếu thời gian cuối tuần | Kiểm tra và viết báo cáo song song, dành ngày 24/12 cho chạy lại và sửa lỗi |
| Test phát hiện lỗi triển khai | Sửa lỗi có bằng chứng, ghi lại lần đánh giá bị ảnh hưởng; không chọn tham số theo điểm test |
| Đến ngày chốt vẫn còn phần chưa kiểm chứng | Báo rõ phần còn thiếu và thống nhất lại mốc; không ghi nhận đã hoàn thành hoặc bịa kết quả |

Các mốc giữa tuần là hạn bàn giao nội bộ để phần sau bắt đầu, có thể điều phối người hỗ trợ khi vướng. Không bỏ kiểm tra chống leakage, đầu vào lỗi hoặc chạy lại toàn luồng để kịp mốc.

Lịch chưa có tên thành viên hoặc hạn nộp chính thức. Đây là kế hoạch, chưa xác nhận các checkpoint đã hoàn thành; tài liệu này không thực hiện code hoặc huấn luyện mô hình.
