import numpy as np

FUNCTION_WORDS = {
    "pronoun": ["之", "其", "此", "是", "彼", "我", "吾", "汝", "爾", "若",
                "誰", "孰", "何", "己", "自"],
    "adverb": ["亦", "又", "復", "皆", "悉", "咸", "俱", "並", "共", "即",
               "便", "乃", "已", "既", "曾", "常", "恒", "更", "尚", "猶",
               "甚", "最", "極", "但", "唯", "獨", "必", "當", "應", "須",
               "遂", "方", "始", "終", "略", "遍", "漸", "各", "相"],
    "negation": ["不", "無", "非", "未", "莫", "勿", "弗"],
    "preposition": ["於", "于", "以", "為", "與", "從", "由", "向", "在",
                    "因", "依", "至", "隨", "將"],
    "conjunction": ["而", "則", "且", "故", "如", "雖", "然", "或", "及",
                    "設", "假使", "是故", "然則", "於是", "然後", "乃至", "況"],
    "particle": ["也", "者", "矣", "焉", "耳", "乎", "哉", "夫", "蓋", "所", "而已"],
    "quantifier": ["諸", "眾", "一切", "一", "二", "三", "十", "百", "千",
                   "萬", "無量", "若干", "每", "凡", "種種", "餘"],
    "formula": ["如是", "我聞", "一時", "爾時", "是時", "復次", "何以故",
                "所以者何", "是名", "名為", "所謂", "譬如", "猶如", "云何",
                "何等", "當知", "是為", "若有", "作是念", "作是言"],
}


def get_word_list(include_formula=True):
    words, groups = [], []
    for group, group_words in FUNCTION_WORDS.items():
        if group == "formula" and not include_formula:
            continue
        for w in group_words:
            if w not in words:
                words.append(w)
                groups.append(group)
    return words, groups


def count_function_words(text, words):
    counts = {}
    remaining = text
    for word in sorted(words, key=len, reverse=True):
        n = remaining.count(word)
        counts[word] = n
        if n and len(word) > 1:
            remaining = remaining.replace(word, "\x00" * len(word))
    return counts


def extract_function_word_features(texts, include_formula=True, add_group_totals=True):
    words, groups = get_word_list(include_formula=include_formula)

    X = np.zeros((len(texts), len(words)), dtype=np.float32)
    for i, text in enumerate(texts):
        counts = count_function_words(text, words)
        length = max(len(text), 1)
        for j, w in enumerate(words):
            X[i, j] = counts[w] / length * 1000

    names = ["fw::" + w for w in words]

    if add_group_totals:
        groups_arr = np.array(groups)
        unique_groups = list(dict.fromkeys(groups))
        totals = np.zeros((len(texts), len(unique_groups)), dtype=np.float32)
        for j, g in enumerate(unique_groups):
            totals[:, j] = X[:, groups_arr == g].sum(axis=1)
        X = np.hstack([X, totals])
        names += ["fw_group::" + g for g in unique_groups]

    return X, names
