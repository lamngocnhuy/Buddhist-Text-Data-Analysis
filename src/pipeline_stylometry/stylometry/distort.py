from collections import Counter

DISTORT = "＊"


def top_chars(texts, folders, k):
    works = {}
    for text, folder in zip(texts, folders):
        works.setdefault(folder, set()).update(text)
    count = Counter(ch for chars in works.values() for ch in chars)
    xep_hang = sorted(count.items(), key=lambda x: (-x[1], x[0]))
    return {ch for ch, _ in xep_hang[:k]}


def distort_text(text, keep):
    return "".join(ch if ch in keep else DISTORT for ch in text)
