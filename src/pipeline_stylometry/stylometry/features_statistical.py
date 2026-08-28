import math
from collections import Counter
import numpy as np
from .preprocess import PUNCTUATION, split_sentences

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


def get_bigrams(text):
    return [text[i:i + 2] for i in range(len(text) - 1)]


def top_k_ratio(text, k):
    if not text:
        return 0.0
    return sum(c for _, c in Counter(text).most_common(k)) / len(text)


def compute_statistical_features(text, text_punct, mattr_window=100):
    features = {}

    # (1) độ dài - lấy log để phân bố bớt lệch
    features["n_chars"] = math.log1p(len(text))
    features["n_unique_chars"] = math.log1p(len(set(text)))

    # (2) độ phong phú từ vựng
    features["ttr"] = ttr(text)
    features["root_ttr"] = root_ttr(text)
    features["herdan_c"] = herdan_c(text)
    features["mattr"] = mattr(text, mattr_window)
    features["hapax_ratio"] = hapax_ratio(text, 1)
    features["dis_legomena_ratio"] = hapax_ratio(text, 2)
    features["yule_k"] = yule_k(text)

    # (3) entropy
    bigrams = get_bigrams(text)
    entropy_uni = shannon_entropy(list(text))
    entropy_bi = shannon_entropy(bigrams)
    features["entropy_unigram"] = entropy_uni
    features["entropy_bigram"] = entropy_bi
    # tỉ số thấp nghĩa là văn bản dùng nhiều cụm cố định
    features["entropy_ratio"] = entropy_bi / entropy_uni if entropy_uni else 0.0
    features["bigram_repeat_rate"] = (
        1 - len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    )

    # (4) độ tập trung ký tự
    for k in (1, 5, 10, 20):
        features[f"top{k}_char_ratio"] = top_k_ratio(text, k)

    # (5) cấu trúc câu và dấu câu (tính trên bản còn giữ dấu câu)
    sentences = split_sentences(text_punct)
    lengths = [len(s) for s in sentences]
    features["n_sentences"] = len(sentences)
    features["sent_len_mean"] = float(np.mean(lengths)) if lengths else 0.0
    features["sent_len_std"] = float(np.std(lengths)) if len(lengths) > 1 else 0.0
    features["sent_len_max"] = float(max(lengths)) if lengths else 0.0

    m = max(len(text_punct), 1)
    features["punct_ratio"] = sum(1 for ch in text_punct if ch in PUNCTUATION) / m
    for name, ch in [("comma", "，"), ("period", "。"), ("enum", "、"), ("semicolon", "；"), ("question", "？")]:
        features[f"punct_{name}_ratio"] = text_punct.count(ch) / m

    return features


def extract_statistical_features(texts, texts_punct, mattr_window=100):
    if len(texts) == 0:
        raise ValueError("Danh sách văn bản rỗng, không trích được đặc trưng thống kê.")

    rows = [compute_statistical_features(t, p, mattr_window)
            for t, p in zip(texts, texts_punct)]
    names = list(rows[0].keys())
    X = np.array([[row[name] for name in names] for row in rows], dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, ["stat::" + name for name in names]
