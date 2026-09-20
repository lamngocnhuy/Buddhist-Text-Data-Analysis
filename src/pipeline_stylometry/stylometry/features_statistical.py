import math
from collections import Counter

import numpy as np


def ttr(text):
    return len(set(text)) / len(text) if text else 0.0


def mattr(text, window=100):
    if len(text) <= window:
        return ttr(text)
    return float(np.mean([len(set(text[i:i + window])) / window for i in range(len(text) - window + 1)]))


def hapax_ratio(text, times=1):
    counts = Counter(text)
    return sum(1 for c in counts.values() if c == times) / len(counts) if counts else 0.0


def yule_k(text):
    n = len(text)
    if n < 2:
        return 0.0
    s2 = sum(c * c for c in Counter(text).values())
    return 10000 * (s2 - n) / (n * n)


def shannon_entropy(items):
    if len(items) == 0:
        return 0.0
    total = len(items)
    return -sum(c / total * math.log2(c / total) for c in Counter(items).values())


def top_k_ratio(text, k):
    return sum(c for _, c in Counter(text).most_common(k)) / len(text) if text else 0.0


def compute_statistical_features(text, stat_len=300, mattr_window=100):
    text = text[:stat_len]
    bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
    entropy_uni = shannon_entropy(list(text))
    entropy_bi = shannon_entropy(bigrams)

    features = {
        "ttr": ttr(text),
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
    return features


def extract_statistical_features(texts, stat_len=300, mattr_window=100):
    rows = [compute_statistical_features(t, stat_len, mattr_window) for t in texts]
    names = list(rows[0])
    X = np.array([[row[n] for n in names] for row in rows], dtype=np.float32)
    return np.nan_to_num(X), ["stat::" + n for n in names]
