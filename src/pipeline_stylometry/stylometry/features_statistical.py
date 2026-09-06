import math
from collections import Counter
import numpy as np

from .preprocess import PUNCTUATION, split_sentences

PUNCT_FEATURES = [
    "n_sentences", "sent_len_mean", "sent_len_std", "sent_len_max",
    "punct_ratio", "punct_comma_ratio", "punct_period_ratio",
    "punct_enum_ratio", "punct_semicolon_ratio", "punct_question_ratio",
]


def ttr(text):
    return len(set(text)) / len(text) if text else 0.0


def root_ttr(text):
    return len(set(text)) / math.sqrt(len(text)) if text else 0.0


def herdan_c(text):
    if len(text) < 2 or len(set(text)) < 2:
        return 0.0
    return math.log(len(set(text))) / math.log(len(text))


def mattr(text, window=100):
    if not text:
        return 0.0
    if len(text) <= window:
        return ttr(text)
    values = [len(set(text[i:i + window])) / window for i in range(len(text) - window + 1)]
    return float(np.mean(values))


def hapax_ratio(text, times=1):
    if not text:
        return 0.0
    counts = Counter(text)
    return sum(1 for c in counts.values() if c == times) / len(counts)


def yule_k(text):
    n = len(text)
    if n < 2:
        return 0.0
    freq_of_freq = Counter(Counter(text).values())
    s2 = sum(i * i * v for i, v in freq_of_freq.items())
    return 10000 * (s2 - n) / (n * n)


def shannon_entropy(items):
    if len(items) == 0:
        return 0.0
    counts = Counter(items)
    total = len(items)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def top_k_ratio(text, k):
    if not text:
        return 0.0
    return sum(c for _, c in Counter(text).most_common(k)) / len(text)


def _punct_features(text_punct):
    lengths = [len(s) for s in split_sentences(text_punct)]
    m = max(len(text_punct), 1)

    features = {
        "n_sentences": len(lengths),
        "sent_len_mean": float(np.mean(lengths)) if lengths else 0.0,
        "sent_len_std": float(np.std(lengths)) if len(lengths) > 1 else 0.0,
        "sent_len_max": float(max(lengths)) if lengths else 0.0,
        "punct_ratio": sum(1 for ch in text_punct if ch in PUNCTUATION) / m,
    }
    for name, ch in [("comma", "，"), ("period", "。"), ("enum", "、"), ("semicolon", "；"), ("question", "？")]:
        features[f"punct_{name}_ratio"] = text_punct.count(ch) / m
    return features


def compute_statistical_features(text, text_punct, mattr_window=100, include_punct=False):
    bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
    entropy_uni = shannon_entropy(list(text))
    entropy_bi = shannon_entropy(bigrams)

    features = {
        "n_chars": math.log1p(len(text)),
        "n_unique_chars": math.log1p(len(set(text))),
        "ttr": ttr(text),
        "root_ttr": root_ttr(text),
        "herdan_c": herdan_c(text),
        "mattr": mattr(text, mattr_window),
        "hapax_ratio": hapax_ratio(text, 1),
        "dis_legomena_ratio": hapax_ratio(text, 2),
        "yule_k": yule_k(text),
        "entropy_unigram": entropy_uni,
        "entropy_bigram": entropy_bi,
        "entropy_ratio": entropy_bi / entropy_uni if entropy_uni else 0.0,
        "bigram_repeat_rate": 1 - len(set(bigrams)) / len(bigrams) if bigrams else 0.0,
    }
    for k in (1, 5, 10, 20):
        features[f"top{k}_char_ratio"] = top_k_ratio(text, k)

    if include_punct:
        features.update(_punct_features(text_punct))
    return features


def extract_statistical_features(texts, texts_punct, mattr_window=100, include_punct=False):
    if len(texts) == 0:
        raise ValueError("Danh sách văn bản rỗng.")

    rows = [compute_statistical_features(t, p, mattr_window, include_punct) for t, p in zip(texts, texts_punct)]
    names = list(rows[0])
    X = np.array([[row[n] for n in names] for row in rows], dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, ["stat::" + n for n in names]
