# Quy tắc làm việc chung

Áp dụng cho mọi thành viên và AI hỗ trợ dự án. Không yêu cầu cài skill hay công cụ AI cụ thể.

Các rule chung và template được giữ tại [chỉ mục agents](README.md). Dùng các phần phù hợp theo chỉ mục; khi có mâu thuẫn, ưu tiên yêu cầu riêng trong file này. Không loại bỏ cả tài liệu chỉ vì một vài điều khoản chưa hợp phạm vi.

## 1. Mục tiêu và phạm vi

- Làm bài tập phân loại email spam theo [đề bài PDF](../doc/ML%20project_%20Classifying%20Spam%20Emails.pdf).
- Ưu tiên đúng yêu cầu, gọn, dễ hiểu, dễ chạy lại và dễ trình bày. Không tự đặt thêm tiêu chí chấm điểm.
- Làm phần tối thiểu đáp ứng đầy đủ yêu cầu. Không tự thêm tính năng, lớp trung gian, kiến trúc hoặc cấu hình cho nhu cầu chưa có.
- Nếu yêu cầu chưa rõ hoặc lựa chọn làm thay đổi hướng bài, trao đổi và chốt trước khi triển khai.

## 2. Code và cấu trúc

- Đọc phần code liên quan và các nơi sử dụng trước khi sửa; tận dụng code và thư viện đang có.
- Chọn notebook, script hoặc thư mục `src` theo nhu cầu thực tế; không bắt buộc một cấu trúc. Chỉ tách khi giúp chạy lại, tái sử dụng hoặc đọc hiểu rõ hơn.
- Dùng tiếng Anh cho tên biến, hàm; tiếng Việt cho giải thích, markdown và trao đổi.
- Viết code rõ ràng; comment giải thích lý do khi cần, tránh nhắc lại điều code đã thể hiện.
- Giữ kiểm tra đầu vào và xử lý lỗi cần thiết. Không đổi sự đơn giản lấy kết quả sai hoặc nguy cơ mất dữ liệu.
- Không đưa mật khẩu, token hoặc email cá nhân nhạy cảm vào code, output notebook, tài liệu hay Git. Chỉ dùng ví dụ giả lập hoặc dữ liệu được phép chia sẻ.
- Chỉ sửa trong phạm vi công việc; không tự hoàn tác hay ghi đè phần việc của thành viên khác.

## 3. Dữ liệu và mô hình

- Giữ nguyên [CSV gốc](../dataset/emails.csv). Xử lý trên dữ liệu đã nạp hoặc lưu đầu ra riêng.
- Nguồn dữ liệu do thành viên cung cấp: [Kaggle — Spam email Dataset](https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset/data). Chưa đối chiếu CSV trong dự án với bản trên Kaggle hoặc xác minh giấy phép; không ghi là đã xác minh khi chưa kiểm tra.
- Trước khi huấn luyện, kiểm tra các cột `text`, `spam`, dữ liệu thiếu, nhãn hợp lệ (`0`: không spam, `1`: spam) và bản ghi trùng. Ghi rõ cách xử lý; không tự gán nhãn cho dữ liệu thiếu hoặc nhãn không hợp lệ.
- Không để cùng nội dung email xuất hiện ở cả tập huấn luyện và kiểm thử. Nếu cùng nội dung có nhãn mâu thuẫn, kiểm tra và giải thích cách xử lý trước khi dùng.
- Cố định seed và chia dữ liệu có giữ tỷ lệ nhãn. Chỉ fit TF-IDF trên tập huấn luyện rồi transform tập kiểm thử.
- Ghi rõ bước làm sạch văn bản và dùng cùng cách xử lý khi huấn luyện, kiểm thử và dự đoán email mới. Mọi bước học từ dữ liệu chỉ được fit trên phần huấn luyện; nếu cần chọn tham số, dùng validation hoặc cross-validation trên phần huấn luyện.
- Hoàn thiện baseline TF-IDF và Naive Bayes trước; chỉ thêm mô hình hoặc tuning khi có yêu cầu đã chốt.
- Báo accuracy, precision, recall, F1 cho nhãn spam và confusion matrix có ghi rõ thứ tự nhãn. Không chọn mô hình hoặc tham số dựa trên tập kiểm thử cuối cùng.
- Chỉ báo kết quả thực sự đã chạy; ghi rõ điều kiện chạy và giới hạn. Không bịa số liệu hoặc khẳng định khả năng áp dụng thực tế khi chưa kiểm chứng.
- Khi hoàn thiện bài, có ví dụ dự đoán email mới bằng vectorizer và mô hình đã fit; kiểm tra đầu vào rỗng hoặc sai kiểu. Không fit lại khi dự đoán, không tự mở rộng thành website, API hoặc dịch vụ triển khai.

## 4. Kiểm chứng và tài liệu

- Sau thay đổi ảnh hưởng dữ liệu hoặc mô hình, chạy lại luồng chính từ đầu; với notebook, khởi động lại kernel và chạy các cell theo thứ tự.
- Logic mới đáng kể cần một kiểm tra nhỏ có ý nghĩa (test hoặc assert). Sửa văn bản, định dạng đơn giản không cần thêm test code.
- Ghi cách chạy, phụ thuộc cần thiết và kết quả đã kiểm chứng vào tài liệu liên quan; không ghi thao tác chưa làm là đã hoàn thành.
- Khi thêm phụ thuộc đã được duyệt, cập nhật requirements.txt và ghi môi trường đã kiểm chứng. Dùng đường dẫn phù hợp từ thư mục gốc dự án, không gắn đường dẫn tuyệt đối theo máy cá nhân vào code.
- Nếu không chạy được kiểm chứng do thiếu môi trường hoặc dữ liệu, ghi rõ nguyên nhân và phần chưa kiểm tra; không tuyên bố thay đổi đã được xác minh.
- Cập nhật [AI_USAGE.md](../AI_USAGE.md) theo thay đổi đáng kể có AI hỗ trợ, không cần ghi mọi lượt chat. Nêu mục đích, phần AI hỗ trợ, phần thành viên thực hiện và cách kiểm chứng.
- Chỉ ghi đóng góp của thành viên khi có bằng chứng hoặc người đó xác nhận.
- Khi bàn giao, nêu thay đổi, cách kiểm chứng và phần chưa kiểm tra hoặc giới hạn còn lại.

## 5. Quyền thao tác của AI

- Được đọc, phân tích, sửa nội bộ và chạy kiểm chứng trong phạm vi đã thống nhất. Tự xử lý chi tiết thông thường sau khi chốt hướng.
- Phải hỏi trước khi xóa hoặc ghi đè dữ liệu gốc, thêm thư viện, đổi hướng bài, commit, push, xuất bản hoặc gửi nội dung dự án ra ngoài.
- Yêu cầu rõ ràng của người dùng cho chính thao tác đó được tính là cho phép; không hỏi lại cùng một quyền đã được cấp trong phiên.
- Không suy đoán yêu cầu quan trọng. Nêu vấn đề và hỏi khi thiếu thông tin làm thay đổi kết quả hoặc phạm vi công việc.
