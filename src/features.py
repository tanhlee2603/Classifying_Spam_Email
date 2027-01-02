"""TF-IDF và đặc trưng bổ sung: mọi bước fit chỉ dùng train (TV4)."""
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler


def build_features(splits, ngram_range=(1, 1)):
    """Trả về (vectorizer, {tên tập: ma trận thưa})."""
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=ngram_range)
    matrices = {"train": vectorizer.fit_transform(splits["train"]["clean_text"])}
    for name, data in splits.items():
        if name != "train":
            matrices[name] = vectorizer.transform(data["clean_text"])
    return vectorizer, matrices


def extra_features(texts):
    """Đếm đặc trưng từ text gốc (trước khi bỏ dấu câu và chuyển chữ thường)."""
    return pd.DataFrame({
        "exclamations": texts.str.count("!"),
        "dollars": texts.str.count(r"\$"),
        "uppercase_ratio": texts.str.count("[A-Z]") / texts.str.len().clip(lower=1),
        "length": texts.str.len(),
    })


def build_engineered_features(splits, ngram_range=(1, 1)):
    """TF-IDF ghép đặc trưng bổ sung. Trả về (vectorizer, scaler, ma trận)."""
    vectorizer, tfidf = build_features(splits, ngram_range)
    scaler = MaxAbsScaler().fit(extra_features(splits["train"]["text"]))
    matrices = {}
    for name, matrix in tfidf.items():
        extra = scaler.transform(extra_features(splits[name]["text"]))
        matrices[name] = hstack([matrix, csr_matrix(extra)]).tocsr()
    return vectorizer, scaler, matrices
