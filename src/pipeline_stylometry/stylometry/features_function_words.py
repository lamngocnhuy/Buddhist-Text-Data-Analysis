from typing import List
from collections import Counter
import numpy as np

FUNCTION_WORDS = [
    "也", "矣", "焉", "乎", "哉", "耶", "歟", "耳", "爾",
    "之", "其", "此", "彼", "是", "斯", "夫", "者",
    "而", "則", "若", "雖", "然", "且", "又", "亦", "或", "乃", "故", "蓋",
    "以", "于", "與", "為", "自", "從", "由", "因", "對",
    "不", "無", "非", "未", "莫", "勿", "毋", "可", "能", "欲", "得", "足",
    "所", "皆", "咸", "俱", "各", "每", "凡", "獨", "惟", "但", "只",
]


class FunctionWordFeatures:
    def __init__(self, function_words: List[str] = None, normalize: bool = True):
        self.function_words = list(function_words or FUNCTION_WORDS)
        self.normalize = normalize
        self.vocab = {w: i for i, w in enumerate(self.function_words)}

    def transform(self, texts: List[str]):
        features = []
        for text in texts:
            counter = Counter(text)
            total = len(text) if self.normalize and len(text) > 0 else 1
            vec = np.zeros(len(self.function_words), dtype=np.float32)
            for word, idx in self.vocab.items():
                vec[idx] = counter.get(word, 0) / total
            features.append(vec)
        return np.asarray(features, dtype=np.float32)

    def get_feature_names(self):
        return [f"fw_{w}" for w in self.function_words]
