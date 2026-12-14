# Báo cáo kết quả

Tuân theo [quy tắc chung](../AGENTS.md).

- Mỗi nhóm kết quả ghi rõ mô hình, dữ liệu, cách chia tập, seed và cách tính; không cần lặp lại ngữ cảnh cho từng con số.
- Báo accuracy, precision, recall, F1 cho nhãn spam và confusion matrix có thứ tự nhãn rõ.
- Giải thích ngắn ý nghĩa metric: precision phản ánh độ chính xác của cảnh báo spam; recall phản ánh tỷ lệ spam được tìm thấy.
- Phân biệt kết quả huấn luyện, validation và kiểm thử. Không dùng tập kiểm thử cuối cùng để chọn tham số.
- Ghi cách xem hoặc chạy lại kết quả; chỉ ghi tác giả, thời gian và môi trường khi đã biết.
- Nêu giới hạn hoặc trường hợp lỗi đáng chú ý; không bịa số liệu hoặc suy rộng kết quả.
- Không bắt buộc GFLOPs, img/s, VRAM, checkpoint hoặc khối 5W1H riêng cho từng metric.
