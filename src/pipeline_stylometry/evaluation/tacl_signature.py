import json
import re
from pathlib import Path

import pandas as pd

PAIR_RE = re.compile(r"diff_asym_(.+)_vs_(.+)\.csv$")


def parse_pair(filename):
    m = PAIR_RE.match(filename)
    if not m:
        return None
    return m.group(1), m.group(2)


def peek_ngram_column(path):
    header = pd.read_csv(path, nrows=0)
    for col in header.columns:
        if "ngram" in col.lower():
            return col
    return header.columns[0]


def load_diff_ngrams(path, min_len=2, max_len=8, chunksize=200000):
    col = peek_ngram_column(path)
    ngrams = set()
    for chunk in pd.read_csv(path, usecols=[col], chunksize=chunksize):
        s = chunk[col].dropna().astype(str).str.strip()
        s = s[(s.str.len() >= min_len) & (s.str.len() <= max_len)]
        ngrams.update(s.unique().tolist())
    return ngrams


def load_all_pairs(diff_dir, min_len=2, max_len=8):
    diff_dir = Path(diff_dir)
    pairs = {}
    for path in sorted(diff_dir.glob("diff_asym_*_vs_*.csv")):
        parsed = parse_pair(path.name)
        if parsed is None:
            continue
        a, b = parsed
        pairs[(a, b)] = load_diff_ngrams(path, min_len, max_len)
    return pairs


def build_signatures(diff_dir, translators, min_len=2, max_len=8):
    pairs = load_all_pairs(diff_dir, min_len, max_len)
    signatures = {}
    for t in translators:
        sets_for_t = [s for (a, b), s in pairs.items() if a == t]
        if not sets_for_t:
            continue
        sig = sets_for_t[0]
        for s in sets_for_t[1:]:
            sig = sig & s
        signatures[t] = sig
    return signatures, pairs


def save_signatures(signatures, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {t: sorted(s) for t, s in signatures.items()}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out_path


def load_signatures(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {t: set(v) for t, v in data.items()}
