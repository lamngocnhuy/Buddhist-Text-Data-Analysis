import re
from collections import Counter

MASK = "〇"
DISTORT = "＊"

TRANSLIT_CHARS = (
    "囉嚩哩麼灑野羅曳曩拏藥姹㘑吒頗唎嚕叉婆尾耶鑁覩庾恥他吠縛怛㗚摩日那孃咤喻跢儞囕娜梵波迦跛㘕莽孕銘"
    "俱邏穰諦擔隷瑟謨賀栗嚧焰抳察唵吽誐紇唧攞儗仡泮弭憾喃噁孽冐惹哆播捻韈魯蘖弩矩努戍謎枳娑馱拄斛閼捺素莎"
    "祖膩訖薩訶引"
)

WEAK_CHARS = set("薩摩訶婆耶羅波迦那他日叉娑俱邏野梵馱賀謨引")
STRONG_CHARS = set(TRANSLIT_CHARS) - WEAK_CHARS

NAMES = [
    "須菩提", "舍利弗", "舍利子", "目犍連", "大目犍連", "摩訶迦葉", "迦葉", "阿難陀", "阿難", "富樓那", "迦旃延",
    "阿那律", "優波離", "羅睺羅", "憍陳如", "須跋陀羅", "提婆達多", "瞿曇", "阿闍世", "頻婆娑羅", "波斯匿",
    "彌勒", "文殊師利", "文殊", "觀世音", "觀自在", "普賢", "金剛手", "虛空藏", "地藏", "維摩詰", "維摩", "善財",
    "釋迦牟尼", "釋迦", "毘盧遮那", "阿彌陀", "阿閦", "藥師", "帝釋", "梵王",
    "舍衛國", "舍衛城", "王舍城", "祇樹給孤獨園", "祇園", "給孤獨", "耆闍崛山", "靈鷲山", "鹿野苑", "波羅奈",
    "迦毘羅衛", "毘舍離", "拘尸那", "摩竭陀", "憍薩羅",
]

RE_ANNOTATION = re.compile("二合|三合")
RE_TRANSLIT = re.compile(f"[{TRANSLIT_CHARS}]{{2,}}")
RE_NAMES = re.compile("|".join(sorted(NAMES, key=len, reverse=True)))


def mask_run(match):
    run = match.group(0)
    strong = sum(ch in STRONG_CHARS for ch in run)
    return MASK if strong >= 2 else run


def mask_content(text):
    text = RE_ANNOTATION.sub("", text)
    text = RE_TRANSLIT.sub(mask_run, text)
    return RE_NAMES.sub(MASK, text)


def top_chars(texts, folders, k):
    works = {}
    for text, folder in zip(texts, folders):
        works.setdefault(folder, set()).update(text)
    count = Counter(ch for chars in works.values() for ch in chars)
    return {ch for ch, _ in count.most_common(k)}


def distort_text(text, keep):
    return "".join(ch if ch in keep else DISTORT for ch in text)
