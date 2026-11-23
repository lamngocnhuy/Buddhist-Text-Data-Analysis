import numpy as np
import pandas as pd

CANDIDATES = {
    "đại từ": ["之", "其", "此", "是", "彼", "斯", "我", "吾", "汝", "爾", "若", "誰", "孰", "何", "己", "自"],
    "phó từ": ["亦", "又", "復", "皆", "悉", "咸", "俱", "並", "共", "即", "便", "乃", "已", "既", "曾", "常",
               "恒", "更", "尚", "猶", "甚", "最", "極", "但", "唯", "獨", "必", "當", "應", "須", "遂", "方",
               "始", "終", "各", "相", "頗", "寧", "豈"],
    "phủ định": ["不", "無", "非", "未", "莫", "勿", "弗", "靡"],
    "giới từ": ["於", "于", "以", "為", "與", "從", "由", "向", "在", "因", "依", "至", "隨", "將"],
    "liên từ": ["而", "則", "且", "故", "如", "雖", "然", "或", "及", "設", "假使", "是故", "然則", "於是",
                "然後", "乃至", "況", "若復", "所以"],
    "trợ từ": ["也", "者", "矣", "焉", "耳", "乎", "哉", "夫", "蓋", "所", "而已", "耶", "歟"],
    "lượng từ": ["諸", "眾", "一切", "每", "凡", "種種", "餘", "若干"],
    "công thức": ["如是", "爾時", "是時", "復次", "何以故", "所以者何", "是名", "名為", "所謂", "譬如",
                  "猶如", "云何", "何等", "當知", "是為", "作是念", "作是言", "白佛言", "佛告"],
}

COMPOUNDS = [
    "如來", "真如", "如實", "如理", "如法", "無明", "無常", "無我", "無為", "無漏", "無上", "無生",
    "自性", "自在", "所緣", "所依", "不還", "不退", "彼岸", "此岸", "相應", "相續", "法相", "阿若",
]


def get_candidates():
    rows = [(w, g) for g, words in CANDIDATES.items() for w in words]
    return pd.DataFrame(rows, columns=["hư từ", "nhóm"]).drop_duplicates("hư từ").reset_index(drop=True)


def mask_compounds(text):
    for term in COMPOUNDS:
        text = text.replace(term, "〇" * len(term))
    return text


def count_matrix(texts, words):
    X = np.zeros((len(texts), len(words)), dtype=np.float32)
    for i, text in enumerate(texts):
        masked = mask_compounds(text)
        length = max(len(text), 1)
        for j, w in enumerate(words):
            source = masked if len(w) == 1 else text
            X[i, j] = source.count(w) / length * 1000
    return X


def select_function_words(texts, folders, labels, top_k=40, min_freq=0.5):
    table = get_candidates()
    words = table["hư từ"].tolist()
    X = pd.DataFrame(count_matrix(list(texts), words), columns=words)
    X["folder"] = np.asarray(folders)
    X["translator"] = np.asarray(labels)

    work_mean = X.groupby(["translator", "folder"])[words].mean()
    translator_mean = work_mean.groupby("translator").mean()
    within = X.groupby("folder")[words].var().mean()

    table["tần suất/1000"] = X[words].mean().to_numpy()
    table["phương sai giữa dịch giả"] = translator_mean.var().to_numpy()
    table["phương sai trong tác phẩm"] = within.to_numpy()
    table["điểm"] = table["phương sai giữa dịch giả"] / (table["phương sai trong tác phẩm"] + 1e-6)

    table = table[table["tần suất/1000"] >= min_freq]
    table = table.sort_values(["điểm", "hư từ"], ascending=[False, True]).reset_index(drop=True)
    table["được chọn"] = table.index < top_k
    return table.round(4), table["hư từ"].head(top_k).tolist()


def extract_function_word_features(texts, words):
    return count_matrix(list(texts), words), ["fw::" + w for w in words]
