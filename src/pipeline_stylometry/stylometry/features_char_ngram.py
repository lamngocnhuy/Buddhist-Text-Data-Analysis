import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def work_frequency(texts, folders, ngram_range=(1, 3)):
    counter = CountVectorizer(analyzer="char", ngram_range=ngram_range, min_df=2, binary=True, lowercase=False)
    X = counter.fit_transform(texts)

    codes, works = pd.factorize(np.asarray(folders))
    W = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(works), len(codes)))

    table = pd.DataFrame({
        "ngram": counter.get_feature_names_out(),
        "số chunk": np.asarray(X.sum(axis=0)).ravel(),
        "số tác phẩm": np.asarray(((W @ X) > 0).sum(axis=0)).ravel(),
    })
    table["n"] = table["ngram"].str.len()
    return table, len(works)


def select_char_ngrams(texts, folders, ngram_range=(1, 3), min_work_ratio=0.1, max_features=5000):
    table, n_works = work_frequency(texts, folders, ngram_range)
    min_works = max(2, int(np.ceil(min_work_ratio * n_works)))
    kept = table[(table["số tác phẩm"] >= min_works) & ~table["ngram"].str.contains("〇")]
    kept = kept.sort_values(["số chunk", "ngram"], ascending=[False, True]).head(max_features)
    return kept["ngram"].tolist(), min_works


def build_char_ngram_vectorizer(vocabulary, ngram_range=(1, 3)):
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        vocabulary=vocabulary,
        sublinear_tf=True,
        lowercase=False,
    )


def get_char_feature_names(vectorizer):
    return ["char::" + ng for ng in vectorizer.get_feature_names_out()]


def count_by_ngram_order(feature_names):
    orders = pd.Series([len(n.split("::")[-1]) for n in feature_names])
    return orders.value_counts().sort_index().rename_axis("n").rename("số đặc trưng").to_frame()


def top_ngrams_by_class(X, y, feature_names, top_k=10):
    y = np.asarray(y)
    rows = []
    for label in np.unique(y):
        mean_in = np.asarray(X[y == label].mean(axis=0)).ravel()
        mean_out = np.asarray(X[y != label].mean(axis=0)).ravel()
        score = mean_in - mean_out
        for rank, i in enumerate(np.argsort(score)[::-1][:top_k], 1):
            rows.append({"dịch giả": label, "hạng": rank, "n-gram": feature_names[i].split("::")[-1], "chênh lệch": round(float(score[i]), 4)})
    return pd.DataFrame(rows).pivot(index="hạng", columns="dịch giả", values="n-gram")
