# Bàn giao dữ liệu thu thập — TV1

## Trạng thái

Đã thêm CSV gốc của nguồn Kaggle vào thư mục `dataset/`. `dataset/emails.csv` hiện có được giữ nguyên. Chưa tạo các tập train/validation/test, chưa làm sạch nội dung email và chưa huấn luyện mô hình.

## Nguồn hiện có (`emails.csv`)

| Trường | Thông tin |
| --- | --- |
| Dataset | Spam email Dataset |
| Tác giả trên Kaggle | jackksoncsie |
| URL | https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset/data |
| License | GNU Lesser General Public License 3.0|
| File gốc trong repo | `dataset/emails.csv` |
| SHA-256 | `a5d0d75d15d370ef2dd3229b30204b18deab6d3fd249206e89a2c58f901bcc77` |

## Nguồn mới

| Trường | Thông tin |
| --- | --- |
| Dataset | Spam Mails Dataset |
| Tác giả trên Kaggle | venky73 |
| URL | https://www.kaggle.com/datasets/venky73/spam-mails-dataset |
| License | CC0: Public Domain |
| File gốc trong repo | [`spam_ham_dataset.csv`](spam_ham_dataset.csv) |
| SHA-256 | `65386c0361eb99c0be3835d6488cbb9dda2ae0575eb37d2ab543c52a2c7619cb` |

File này được giữ nguyên như bản tải xuống. Cột đầu có tên rỗng là chỉ số từ `0` đến `5170`; các cột dữ liệu còn lại là `label`, `text`, `label_num`.

## Kết quả kiểm tra đầu vào

| Nguồn | Số bản ghi | Ham (`0`) | Spam (`1`) | Nội dung duy nhất* | Dòng dư do lặp* |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dataset/emails.csv` hiện có | 5.728 | 4.360 | 1.368 | 5.532 | 196 |
| `dataset/spam_ham_dataset.csv` | 5.171 | 3.672 | 1.499 | 4.894 | 277 |

- CSV mới có 5.171 bản ghi; không thiếu `text`, `label` hoặc `label_num`.
- Nhãn chữ và nhãn số khớp trên toàn bộ file: `ham = 0`, `spam = 1`.
- Trong CSV mới có 241 nhóm nội dung lặp; không có nhóm lặp nào có nhãn mâu thuẫn.
- So với nguồn hiện có, có 19 nội dung trùng; tất cả cùng nhãn ham. Không thấy xung đột nhãn giữa hai nguồn.
- Sau khi gộp hai nguồn và gộp các nội dung trùng, ước tính có **10.407 nội dung duy nhất**: 7.578 ham và 2.829 spam.

\* Khóa phát hiện trùng chỉ dùng để so sánh: chuyển chữ thường, bỏ khoảng trắng đầu/cuối và đổi nhiều khoảng trắng liên tiếp thành một dấu cách. Nội dung gốc không bị sửa. Cách này không phát hiện các email gần giống nhưng có khác biệt trong văn bản.

## Cách kiểm tra và tái lập

Các số liệu trên được lấy bằng Python `csv.DictReader`, đọc CSV theo cấu trúc CSV chuẩn để nội dung email có xuống dòng vẫn được tính là một bản ghi. Sau đó:

1. Đếm bản ghi, giá trị nhãn, ô trống và số giá trị duy nhất của khóa nội dung.
2. So sánh `label` với `label_num`, và `spam` của CSV hiện có.
3. Dùng khóa chuẩn hóa nêu trên để đếm nội dung trùng, phát hiện nhãn mâu thuẫn và đối chiếu các nguồn.
4. Tính SHA-256 để định danh các file đã kiểm tra.

Khi cần kiểm tra lại checksum từ thư mục gốc repo:

```bash
sha256sum dataset/spam_ham_dataset.csv
```

## Hướng dẫn chuẩn bị và split

Chỉ dùng hai nguồn email (`emails.csv`, `spam_ham_dataset.csv`) cho split bài toán. Chỉ dùng khóa chuẩn hóa để kiểm tra/gộp bản ghi trùng; giữ nguyên nội dung email. Trước khi split, thống nhất bảng dữ liệu chung có `text`, `spam`, `source`, kiểm tra nhãn thiếu/không hợp lệ và xem xét các nhóm trùng có nhãn mâu thuẫn. Không tự gán nhãn nếu phát hiện mâu thuẫn.

Có thể tạo các tập cố định bằng Python khi môi trường đã cài `pandas` và `scikit-learn`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split

old = pd.read_csv("dataset/emails.csv")[["text", "spam"]].copy()
old["source"] = "emails.csv"

new = pd.read_csv("dataset/spam_ham_dataset.csv")[["text", "label_num"]]
new = new.rename(columns={"label_num": "spam"})
new["spam"] = new["spam"].map({"0": 0, "1": 1}).fillna(new["spam"])
new["spam"] = pd.to_numeric(new["spam"], errors="raise").astype(int)
new["source"] = "spam_ham_dataset.csv"

data = pd.concat([old, new], ignore_index=True)
data["spam"] = pd.to_numeric(data["spam"], errors="raise").astype(int)
if (
    data["text"].isna().any()
    or data["text"].astype(str).str.strip().eq("").any()
    or not data["spam"].isin([0, 1]).all()
):
    raise ValueError("Có text thiếu hoặc nhãn không hợp lệ; cần rà soát trước khi split.")

data["dedup_key"] = (
    data["text"].astype(str).str.lower()
    .str.replace(r"\s+", " ", regex=True).str.strip()
)
conflicts = data.groupby("dedup_key")["spam"].nunique()
if (conflicts > 1).any():
    raise ValueError("Có nội dung trùng nhưng nhãn mâu thuẫn; cần nhóm quyết định.")
data = data.drop_duplicates("dedup_key", keep="first").drop(columns="dedup_key")

train, remainder = train_test_split(
    data, test_size=0.30, random_state=42, stratify=data["spam"]
)
validation, test = train_test_split(
    remainder, test_size=0.50, random_state=42, stratify=remainder["spam"]
)

for name, split in [
    ("train", train), ("validation", validation), ("test", test)
]:
    split.to_csv(f"dataset/{name}.csv", index=False)
    print(name, len(split), split["spam"].value_counts().sort_index().to_dict())
```

Tỷ lệ đạt xấp xỉ 70/15/15; số dòng thực tế lệch tối đa do làm tròn và cần ghi lại cùng phân bố nhãn khi bàn giao. Cột `source` giúp truy nguyên nguồn, không phải đặc trưng mô hình. Không fit TF-IDF hoặc làm sạch văn bản trong bước collect/split; phần đó thuộc công đoạn sau. Chỉ dùng test để đánh giá cuối sau khi đã chọn cấu hình.

## Việc còn lại

- Nhóm xác nhận bảng thống nhất cho hai nguồn email, cách xử lý nhóm trùng và thống kê split.
- Sau khi thống nhất, tạo và kiểm tra ba file split; chưa đánh dấu checkpoint collect/split hoàn thành trước khi có đầu ra thực tế.
- EDA chi tiết thực hiện trên train theo pipeline nhóm. Không ghi nhận kết quả mô hình ở giai đoạn này.
