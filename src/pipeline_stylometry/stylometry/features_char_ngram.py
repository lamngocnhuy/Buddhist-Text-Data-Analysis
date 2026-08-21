from typing import List
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


class CharNgramFeatures:
    def __init__(
        self,
        ngram_range: tuple = (1, 2),
        max_features: int = 3000,
        use_tfidf: bool = False,
        binary: bool = False,
        min_df: int = 2,
        max_df: float = 0.95,
    ):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.use_tfidf = use_tfidf
        self.binary = binary
        self.min_df = min_df
        self.max_df = max_df

        vectorizer_cls = TfidfVectorizer if use_tfidf else CountVectorizer
        kwargs = dict(
            analyzer="char",
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            lowercase=False,
        )
        if not use_tfidf:
            kwargs["binary"] = binary

        self.vectorizer = vectorizer_cls(**kwargs)
        self.is_fitted = False

    def fit(self, texts: List[str]):
        self.vectorizer.fit(texts)
        self.is_fitted = True
        return self

    def transform(self, texts: List[str]):
        if not self.is_fitted:
            raise RuntimeError("Vectorizer chưa được fit.")
        return self.vectorizer.transform(texts).toarray()

    def fit_transform(self, texts: List[str]):
        self.fit(texts)
        return self.transform(texts)

    def get_feature_names(self) -> List[str]:
        return self.vectorizer.get_feature_names_out().tolist()
