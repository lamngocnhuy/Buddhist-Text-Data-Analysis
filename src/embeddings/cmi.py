import re
from collections import Counter
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sklearn.metrics import mutual_info_score
from utils import config

HAN_RE = re.compile(r"[\u4e00-\u9fff]")

def is_han(ch: str) -> bool:
    return bool(HAN_RE.fullmatch(ch))

def han_count(text: str) -> int:
    return sum(is_han(ch) for ch in str(text))

def extract_ngrams(text: str, ns=(1, 2)) -> list[str]:
    feats = []
    for run in re.findall(r"[\u4e00-\u9fff]+", str(text)):
        for n in ns:
            feats.extend(run[i:i+n] for i in range(len(run) - n + 1))
    return feats

def discretize_freq(freqs, n_positive_bins=config.N_POSITIVE_BINS) -> np.ndarray:
    freqs = np.asarray(freqs, dtype=float)
    states = np.zeros(len(freqs), dtype=np.int8)
    pos = freqs > 0
    vals = freqs[pos]

    if len(vals) == 0:
        return states
    if len(vals) < n_positive_bins:
        states[pos] = 1
        return states

    qs = np.linspace(0, 1, n_positive_bins + 1)[1:-1]
    thresholds = np.unique(np.quantile(vals, qs))
    states[pos] = np.digitize(vals, thresholds, right=True) + 1
    return states

def compute_cmi_score(x, y, z, min_stratum_size=config.MIN_STRATUM_SIZE):
    x, y, z = map(np.asarray, (x, y, z))
    if not (len(x) == len(y) == len(z)):
        raise ValueError("x, y, and z must have the same number of observations")
    if len(x) == 0:
        return 0.0, 0.0
    n_total = len(x)
    score = 0.0
    eligible_n = 0

    for value in np.unique(z):
        idx = z == value
        n = int(idx.sum())
        if n < min_stratum_size:
            continue
        xs, ys = x[idx], y[idx]
        if len(np.unique(ys)) < 2:
            continue

        eligible_n += n
        mi = 0.0 if len(np.unique(xs)) < 2 else mutual_info_score(xs, ys)
        score += (n / n_total) * mi

    return score, eligible_n / n_total

def compute_frequency_cmi(train_docs: pd.DataFrame) -> pd.DataFrame:
    required = {"content", "topic_group", "translator"}
    missing = required - set(train_docs.columns)
    if missing:
        raise ValueError(f"Training documents are missing columns: {sorted(missing)}")
    if train_docs.empty:
        raise ValueError("Cannot fit CMI from an empty training document set")

    counters = [Counter(extract_ngrams(t, (1, 2))) for t in train_docs["content"].astype(str)]
    lengths = np.asarray([max(han_count(t), 1) for t in train_docs["content"].astype(str)], dtype=float)

    df_counter = Counter()
    for cnt in counters:
        df_counter.update(cnt.keys())

    vocab = [w for w, dfreq in df_counter.items() if dfreq >= config.CMI_MIN_DF]
    topics = train_docs["topic_group"].to_numpy()
    translators = train_docs["translator"].to_numpy()

    rows = []
    for w in tqdm(vocab, desc="Fitting Soft CMI"):
        counts = np.fromiter((cnt.get(w, 0) for cnt in counters), dtype=float, count=len(counters))
        x = discretize_freq(counts / lengths * config.FREQ_SCALE)

        topic_cmi, topic_coverage = compute_cmi_score(x, topics, translators)
        translator_cmi, translator_coverage = compute_cmi_score(x, translators, topics)

        rows.append({
            "token": w, "ngram_n": len(w), "doc_freq": df_counter[w],
            "topic_cmi": topic_cmi, "translator_cmi": translator_cmi,
            "topic_coverage": topic_coverage,
            "translator_coverage": translator_coverage,
        })

    scores = pd.DataFrame(rows)
    if scores.empty:
        return pd.DataFrame(columns=[
            "token", "ngram_n", "doc_freq", "topic_cmi", "translator_cmi",
            "topic_coverage", "translator_coverage", "topic_ratio",
            "topic_advantage",
        ])
    scores["topic_ratio"] = (scores["topic_cmi"] + config.EPS) / (scores["translator_cmi"] + config.EPS)
    scores["topic_advantage"] = scores["topic_cmi"] - scores["translator_cmi"]
    return scores


def select_candidates(scores: pd.DataFrame) -> pd.DataFrame:
    selected = []
    for n, group in scores.groupby("ngram_n"):
        min_df = config.MIN_DF_UNIGRAM if n == 1 else config.MIN_DF_BIGRAM
        eligible = group[group["doc_freq"] >= min_df].copy()
        if eligible.empty:
            continue
        threshold = eligible["topic_cmi"].quantile(config.TOPIC_QUANTILE)
        candidates = eligible[
            (eligible["topic_cmi"] >= threshold)
            & (eligible["topic_cmi"] > eligible["translator_cmi"])
            & (eligible["topic_ratio"] >= config.MIN_TOPIC_RATIO)
        ].copy()
        candidates["topic_threshold"] = threshold
        selected.append(candidates)

    if not selected:
        return scores.iloc[0:0].assign(topic_threshold=pd.Series(dtype=float))
    return (
        pd.concat(selected, ignore_index=True)
        .sort_values(
            ["topic_advantage", "topic_cmi", "doc_freq"],
            ascending=False,
        )
        .reset_index(drop=True)
    )


def build_soft_cmi_maps(candidates: pd.DataFrame):
    candidates = candidates.copy()
    candidates["soft_score"] = 0.0
    for _, group in candidates.groupby("ngram_n"):
        lo = group["topic_advantage"].min()
        hi = group["topic_advantage"].max()
        candidates.loc[group.index, "soft_score"] = (
            (group["topic_advantage"] - lo) / (hi - lo + config.EPS)
        )

    uni_soft = dict(zip(
        candidates.loc[candidates["ngram_n"] == 1, "token"],
        candidates.loc[candidates["ngram_n"] == 1, "soft_score"],
    ))
    bi_soft = dict(zip(
        candidates.loc[candidates["ngram_n"] == 2, "token"],
        candidates.loc[candidates["ngram_n"] == 2, "soft_score"],
    ))
    return uni_soft, bi_soft, candidates


def fit_soft_cmi(train_docs: pd.DataFrame):
    scores = compute_frequency_cmi(train_docs)
    candidates = select_candidates(scores)
    uni_soft, bi_soft, _ = build_soft_cmi_maps(candidates)
    return uni_soft, bi_soft

def score_token_positions(tokens: list, uni_soft: dict, bi_soft: dict) -> np.ndarray:
    scores = np.zeros(len(tokens), dtype=np.float32)
    for i, tok in enumerate(tokens):
        if config.PROTECT_FUNCTION_WORDS and tok in config.FUNCTION_WORDS:
            continue
        evidence = []
        if len(tok) == 1 and is_han(tok) and tok in uni_soft:
            evidence.append(uni_soft[tok])
        if i > 0 and (tokens[i - 1] + tok) in bi_soft:
            evidence.append(bi_soft[tokens[i - 1] + tok])
        if i < len(tokens) - 1 and (tok + tokens[i + 1]) in bi_soft:
            evidence.append(bi_soft[tok + tokens[i + 1]])
        if evidence:
            scores[i] = float(np.mean(evidence))
    return scores