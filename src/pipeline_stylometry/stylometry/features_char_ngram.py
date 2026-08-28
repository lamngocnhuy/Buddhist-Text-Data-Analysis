import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def build_char_ngram_vectorizer(ngram_range=(1, 3), max_features=5000, min_df=3, max_df=0.95):
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
        norm="l2",
        lowercase=False,
        token_pattern=None,
    )


def get_char_feature_names(vectorizer):
    return ["char::" + ng for ng in vectorizer.get_feature_names_out()]


def count_by_ngram_order(feature_names):
    result = {}
    for name in feature_names:
        n = len(name.replace("char::", ""))
        result[n] = result.get(n, 0) + 1
    return dict(sorted(result.items()))


def top_ngrams_by_class(X, y, feature_names, top_k=10):
    y = np.asarray(y)
    result = {}
    for label in np.unique(y):
        mean_in = np.asarray(X[y == label].mean(axis=0)).ravel()
        mean_out = np.asarray(X[y != label].mean(axis=0)).ravel()
        score = mean_in - mean_out
        top_idx = np.argsort(score)[::-1][:top_k]
        result[label] = [(feature_names[i], float(score[i])) for i in top_idx]
    return result
