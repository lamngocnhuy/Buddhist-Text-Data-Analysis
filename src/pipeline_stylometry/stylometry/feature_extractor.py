from pathlib import Path
from typing import List, Dict, Optional
import sys
import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline_stylometry.stylometry.preprocess import clean_classical_chinese
from src.pipeline_stylometry.stylometry.features_char_ngram import CharNgramFeatures
from src.pipeline_stylometry.stylometry.features_function_words import FunctionWordFeatures
from src.pipeline_stylometry.stylometry.features_statistical import StatisticalFeatures
from src.pipeline_stylometry.stylometry.feature_validation import validate_feature_matrix


class StylometryFeatureExtractor:
    def __init__(
        self,
        ngram_range: tuple = (1, 2),
        max_ngram_features: int = 2500,
        use_tfidf: bool = False,
        keep_punctuation: bool = False,
        min_df: int = 2,
        max_df: float = 0.95,
        min_length: int = 50,
    ):
        self.char_ngram = CharNgramFeatures(
            ngram_range=ngram_range,
            max_features=max_ngram_features,
            use_tfidf=use_tfidf,
            min_df=min_df,
            max_df=max_df,
        )
        self.function_words = FunctionWordFeatures()
        self.statistical = StatisticalFeatures()
        self.keep_punctuation = keep_punctuation
        self.min_length = min_length
        self.is_fitted = False
        self.feature_names_: List[str] = []

    def _prepare_texts(self, texts: List[str]):
        cleaned = []
        for text in texts:
            clean = clean_classical_chinese(
                text,
                keep_punctuation=self.keep_punctuation,
                min_length=self.min_length,
            )
            cleaned.append(clean if clean is not None else "")
        return cleaned

    def fit(self, texts: List[str]):
        cleaned = self._prepare_texts(texts)
        valid = [text for text in cleaned if text]
        if not valid:
            raise ValueError("Không có văn bản hợp lệ để fit extractor.")

        self.char_ngram.fit(valid)
        self.is_fitted = True
        self.feature_names_ = (
            [f"char_{name}" for name in self.char_ngram.get_feature_names()]
            + self.function_words.get_feature_names()
            + self.statistical.get_feature_names()
        )
        return self

    def transform(self, texts: List[str]):
        if not self.is_fitted:
            raise RuntimeError("Extractor chưa được fit. Hãy gọi fit() trước.")

        cleaned = self._prepare_texts(texts)
        X_ngram = self.char_ngram.transform(cleaned)
        X_fw = self.function_words.transform(cleaned)
        X_stat = self.statistical.transform(cleaned)

        X = np.hstack([X_ngram, X_fw, X_stat]).astype(np.float32)
        if X.shape[1] != len(self.feature_names_):
            raise RuntimeError("Số cột feature không khớp feature_names_.")
        return X

    def fit_transform(self, texts: List[str]):
        self.fit(texts)
        return self.transform(texts)

    def get_feature_names(self):
        if not self.feature_names_:
            raise RuntimeError("Extractor chưa được fit.")
        return self.feature_names_

    def validate(self, X: np.ndarray):
        return validate_feature_matrix(X, self.get_feature_names())

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str):
        return joblib.load(path)


def build_feature_matrix(
    chunks: List[Dict],
    text_key: str = "content",
    label_key: Optional[str] = "translator",
    extractor: Optional[StylometryFeatureExtractor] = None,
    fit: bool = True,
    **extractor_kwargs,
):
    texts = [c.get(text_key, "") for c in chunks]

    labels = None
    if label_key:
        labels = []
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            labels.append(meta.get(label_key) or chunk.get(label_key))
        labels = np.asarray(labels)

    if extractor is None:
        extractor = StylometryFeatureExtractor(**extractor_kwargs)

    X = extractor.fit_transform(texts) if fit else extractor.transform(texts)
    report = extractor.validate(X)
    return X, labels, extractor.get_feature_names(), extractor, report
