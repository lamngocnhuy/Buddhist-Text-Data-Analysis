import math
import os
from collections import Counter
import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from utils.config import ( CHUNKS_DIR, EMB, MERGED_FILE, OUTPUT_TEST, OUTPUT_TRAIN, OUTPUT_VAL)
from utils.utils import load_dataset, load_model_and_tokenizer


def build_idf(corpus):
    total_docs = 0
    doc_freq = Counter()

    for entry in corpus.to_dict("records"):
        for chunk in entry.get("chunks", []):
            text = chunk.get("content", "")

            if not text.strip():
                continue

            total_docs += 1
            doc_freq.update(set(tokenizer.tokenize(text)))

    idf = {
        token: math.log((total_docs + 1) / (freq + 1)) + 1.0
        for token, freq in doc_freq.items()
    }

    return idf


def get_embedding(text, idf):
    if not text or not text.strip():
        return np.zeros( model.config.hidden_size, dtype=np.float32 )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=EMB["max_length"],
        padding=True,
    )

    token_ids = inputs["input_ids"][0]
    token_list = tokenizer.convert_ids_to_tokens(token_ids.tolist())

    weights = torch.tensor(
        [idf.get(tok, EMB["default_idf"]) for tok in token_list],
        dtype=torch.float32,
    )

    attention = inputs["attention_mask"][0].float()
    weights = weights * attention

    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state[0]

    vector = (hidden * weights.unsqueeze(-1)).sum(dim=0)
    norm = weights.sum().clamp_min(1e-9)

    return (vector / norm).cpu().numpy()


def extract_embeddings(corpus, idf):
    cache = {}
    embeddings = []

    records = corpus.to_dict("records")

    for entry in tqdm(
        records,
        desc="Extracting embeddings"
    ):
        chunks = entry.get("chunks", [])

        if len(chunks) < 2:
            continue

        vectors = []

        for chunk in chunks:
            text = chunk.get("content", "")

            if not text.strip():
                continue

            vector = get_embedding(text, idf)

            vectors.append(vector)
            embeddings.append(vector)

        if len(vectors) >= 2:
            cache[entry["folder"]] = vectors

    if not embeddings:
        raise ValueError("No embeddings extracted.")

    corpus_mean = np.stack(embeddings).mean(axis=0)

    return corpus_mean, cache

def compute_similarity(cache, corpus_mean):
    results = []

    for folder, vectors in cache.items():

        for i in range(len(vectors) - 1):

            first = vectors[i]
            second = vectors[i + 1]

            raw = cosine_similarity(
                [first],
                [second]
            )[0, 0]

            centered = cosine_similarity(
                [first - corpus_mean],
                [second - corpus_mean]
            )[0, 0]

            results.append({
                "folder": folder,
                "chunk_i": i,
                "chunk_j": i + 1,
                "meanpool_raw": float(raw),
                "meanpool_centered": float(centered),
            })

    return pd.DataFrame(results)

def stability_stats(series, method):
    mean = series.mean()
    std = series.std(ddof=1) if len(series) > 1 else 0.0
    return {
        "method": method,
        "mean": round(float(mean), 4),
        "std": round(float(std), 4),
        "CV (std/|mean|)": round(float(std / abs(mean)), 4) if abs(mean) > 1e-6 else float("inf"),
        "min": round(float(series.min()), 4),
        "max": round(float(series.max()), 4),
        "n_negative": int((series < 0).sum()),
        "n_total": len(series),
    }


if __name__ == "__main__":
    output_dir = CHUNKS_DIR / "similarity"
    os.makedirs(output_dir, exist_ok=True)

    train_set = load_dataset(OUTPUT_TRAIN)
    val_set = load_dataset(OUTPUT_VAL)
    test_set = load_dataset(OUTPUT_TEST)
    full_set = load_dataset(MERGED_FILE)

    model, tokenizer = load_model_and_tokenizer()
    model.eval()

    idf = build_idf(full_set)

    train_mean, train_cache = extract_embeddings(train_set, idf)
    train_results = compute_similarity(train_cache, train_mean)

    val_mean, val_cache = extract_embeddings(val_set, idf)
    val_results = compute_similarity(val_cache, val_mean)

    test_mean, test_cache = extract_embeddings(test_set, idf)
    test_results = compute_similarity(test_cache, test_mean)

    summary_df = pd.DataFrame([
        stability_stats(train_results["meanpool_raw"], "Train - IDF Mean (raw)"),
        stability_stats(train_results["meanpool_centered"], "Train - IDF Mean (centered)"),
        stability_stats(val_results["meanpool_raw"], "Val - IDF Mean (raw)"),
        stability_stats(val_results["meanpool_centered"], "Val - IDF Mean (centered)"),
        stability_stats(test_results["meanpool_raw"], "Test - IDF Mean (raw)"),
        stability_stats(test_results["meanpool_centered"], "Test - IDF Mean (centered)"),
    ])

    train_results.to_csv(output_dir / "train_similarity_results.csv", index=False)
    val_results.to_csv(output_dir / "val_similarity_results.csv", index=False)
    test_results.to_csv(output_dir / "test_similarity_results.csv", index=False)
    summary_df.to_csv(output_dir / "similarity_summary.csv", index=False)

    print(summary_df.to_string(index=False))