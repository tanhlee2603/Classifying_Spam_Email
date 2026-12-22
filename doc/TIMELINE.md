# Timeline thu thập dữ liệu — 22–24/12/2026

Theo [pipeline](PIPELINE.md), giai đoạn này bắt đầu **thứ Ba 22/12/2026** và kết thúc collect **hết ngày thứ Năm 24/12/2026**. Đây là hạn thu thập dữ liệu, không phải hạn hoàn thành toàn bộ dự án. Lịch cũ 18–24/12 hoàn thành cả bài được thay bằng lịch này.

## 1. Roadmap

| Khoảng thời gian | Trọng tâm | Phụ trách | Đầu ra |
| --- | --- | --- | --- |
| 22–23/12 | Tìm, kiểm tra sơ bộ và thu thập các nguồn phù hợp từ Kaggle/nguồn ngoài | TV1 — Thái Nguyễn tổng hợp, cả nhóm hỗ trợ | File gốc, liên kết nguồn, mô tả nhãn/định dạng, tình trạng quyền sử dụng và vấn đề cần xử lý |
| 24/12, đến hết ngày | Hoàn tất collect, rà soát danh sách nguồn và bàn giao | TV1 tổng hợp | Danh sách nguồn được chọn, file gốc đã có, quy tắc thống nhất schema/nhãn và phần còn thiếu/chưa xác minh |
| Sau collect — chưa chốt ngày | Kiểm tra đầu vào, split 70/15/15 và EDA train | TV1 — Thái Nguyễn | Ba tập cố định, EDA train và kết luận preprocessing/đề xuất đặc trưng |
| Sau split/EDA — chưa chốt ngày | Preprocessing và TF-IDF | TV4 — Huỳnh Hương | Quy trình dùng chung và đặc trưng fit trên train |
| Các bước sau — chưa chốt ngày | Train ba mô hình, validation, test cuối, đóng gói và báo cáo | TV2/TV3/TV5 → TV6 → TV7, cả nhóm | Đầu ra M4–M6 theo pipeline |

Không chia deadline đến từng giờ/file, không yêu cầu số nguồn cố định hoặc ép cân bằng 50/50. Ưu tiên dữ liệu có nhãn và phù hợp bài toán; không gộp nguồn chỉ vì nhiều spam.

## 2. Checkpoint collect

| Checkpoint | Mốc | Nội dung ngắn | Trạng thái |
| --- | --- | --- | --- |
| CP1 — Rà tiến độ | Trong ngày 23/12 | Đã có nguồn nào, còn thiếu gì, cần ai hỗ trợ | Chưa xác nhận hoàn thành |
| CP2 — Chốt collect | **Hết ngày 24/12/2026** | File nguồn, liên kết, schema/nhãn, quyền sử dụng đã biết và vấn đề còn mở; liên hệ M1 của pipeline | Chưa xác nhận hoàn thành |

Chỉ cần cập nhật ba ý **đã có gì — đang vướng gì — cần ai hỗ trợ**, không cần báo cáo riêng. Không đánh dấu hoàn thành khi chưa có bằng chứng; không xem hạn collect là hạn hoàn thành EDA/preprocessing hoặc cả dự án.

## 3. Bàn giao và phối hợp

- Giữ file gốc riêng theo nguồn và ghi nguồn tương ứng; không ghi đè CSV hiện có.
- Dữ liệu subject/body và dữ liệu text cần quy tắc thống nhất được ghi lại. Ghi rõ ánh xạ nhãn; không tự coi nhãn dự đoán là nhãn thật.
- TV1 nhận hỗ trợ collect nhưng chỉ phụ trách đến EDA sau split; không triển khai preprocessing.
- TV4 nhận tập chia và kết luận EDA từ TV1 rồi làm preprocessing/features. Trong khi chờ có thể chuẩn bị code khung, chưa fit trên dữ liệu chưa chia.
- TV2/TV3/TV5 chuẩn bị phần mô hình; TV6 chuẩn bị metric; TV7 chuẩn bị khung báo cáo và tích hợp. Không tạo kết quả giả để khớp tiến độ.
- Khi chốt collect, nhóm thống nhất ngày cho M2–M6; chưa tự gán lại hạn 24/12 cho các phần sau.

## 4. Dự phòng

- Nguồn không tải được/không rõ nhãn hoặc quyền sử dụng: ghi vấn đề trước hạn, ưu tiên nguồn phù hợp đã có; không tự scraping nguồn cần đăng nhập hoặc quyền riêng.
- Có nguy cơ trễ: báo khi biết, không đợi hết ngày 24/12; cả nhóm hỗ trợ kiểm tra nguồn và định dạng.
- Nguồn trùng hoặc khác phân bố/ngôn ngữ: ghi nhận để kiểm tra đầu vào, không gộp một cách máy móc.
- Chưa đủ dữ liệu khi hết hạn: ghi nguồn đã thu được, phần thiếu và cùng chốt bước tiếp theo; không mặc định collect hoàn tất.

Chưa xác nhận checkpoint nào đã hoàn thành; lịch huấn luyện, đánh giá và hạn nộp chính thức chưa được chốt.
