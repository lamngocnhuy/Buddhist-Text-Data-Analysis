from typing import List
from collections import Counter
import numpy as np
from scipy.stats import entropy as scipy_entropy


class StatisticalFeatures:
    def __init__(self):
        self.feature_names = [
            "ttr",
            "root_ttr",
            "log_ttr",
            "entropy",
            "hapax_ratio",
            "yules_k",
            "avg_char_freq",
        ]

    def _compute_one(self, text: str):
        if not text:
            return np.zeros(len(self.feature_names), dtype=np.float32)

        tokens = list(text)
        n_tokens = len(tokens)
        counter = Counter(tokens)
        n_types = len(counter)

        ttr = n_types / n_tokens if n_tokens else 0.0
        root_ttr = n_types / np.sqrt(n_tokens) if n_tokens else 0.0
        log_ttr = (
            np.log(n_types) / np.log(n_tokens)
            if n_tokens > 1 and n_types > 1
            else 0.0
        )

        probs = np.asarray(list(counter.values()), dtype=float) / n_tokens
        ent = float(scipy_entropy(probs, base=2))

        hapax = sum(1 for value in counter.values() if value == 1)
        hapax_ratio = hapax / n_types if n_types else 0.0

        m1 = n_tokens
        m2 = sum(value * value for value in counter.values())
        yules_k = 10000 * (m2 - m1) / (m1 * m1) if m1 else 0.0

        avg_freq = n_tokens / n_types if n_types else 0.0

        return np.asarray(
            [ttr, root_ttr, log_ttr, ent, hapax_ratio, yules_k, avg_freq],
            dtype=np.float32,
        )

    def transform(self, texts: List[str]):
        return np.asarray([self._compute_one(t) for t in texts], dtype=np.float32)

    def get_feature_names(self):
        return self.feature_names
