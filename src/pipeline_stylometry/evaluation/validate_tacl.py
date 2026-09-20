import pandas as pd

from stylometry.features_char_ngram import top_ngrams_by_class


def top_model_ngrams(extractor, X_train, y_train, top_k=50):
    sl = extractor.blocks["char"]
    names = [n.replace("char::", "") for n in extractor.feature_names[sl.start:sl.stop]]
    ranked = top_ngrams_by_class(X_train[:, sl], y_train, names, top_k=top_k)
    return {t: [n for n, _ in items] for t, items in ranked.items()}


def compare_signature_vs_model(signatures, model_ngrams):
    rows = []
    for t, model_list in model_ngrams.items():
        sig = signatures.get(t, set())
        matched = [n for n in model_list if n in sig]
        rows.append({
            "dịch giả": t,
            "top_k": len(model_list),
            "số n-gram TACL": len(sig),
            "trùng khớp": len(matched),
            "tỉ lệ trùng": round(len(matched) / len(model_list), 3) if model_list else 0.0,
            "n-gram trùng": ", ".join(matched[:10]),
        })
    return pd.DataFrame(rows).sort_values("tỉ lệ trùng", ascending=False)
