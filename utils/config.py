from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "01_raw"
CATALOGUE_DIR = ROOT / "data" / "02_catalogue"
CHUNKS_DIR = ROOT / "data" / "03_chunks"
STYLOMETRY_DIR = ROOT / "data" / "04_stylometry"
EMB_DIR = ROOT / "data" / "05_embs"
TACL_DIR = ROOT / "data" / "05_tacl"

MERGED_FILE = CHUNKS_DIR / "chunks_merged.json"
MAPPING_CSV = CATALOGUE_DIR / "final_corpus.csv"
SELECTED_CORPUS = CATALOGUE_DIR / "selected_corpus.csv"

OUTPUT_TRAIN = CHUNKS_DIR / "train.json"
OUTPUT_VAL = CHUNKS_DIR / "val.json"
OUTPUT_TEST = CHUNKS_DIR / "test.json"
OUTPUT_SPLIT_INFO = CHUNKS_DIR / "split_folders.csv"
OUTPUT_BALANCE_TRAIN = CHUNKS_DIR / "balanced_train.json"
CMI_DOCUMENTS = EMB_DIR / "cmi_documents.csv"

EMB = {
    "model_name": "Jihua/bert-ancient-chinese",
    "max_length": 512,
    "default_idf": 1.0,
}

TACL_DIFF_DIR = TACL_DIR / "diff"
TACL_MARKERS = TACL_DIR / "tacl_markers.csv"
FIGURES_DIR = ROOT / "outputs" / "figures"
CHECKPOINTS_DIR = ROOT / "outputs" / "checkpoints"
PREDICTIONS_DIR = ROOT / "outputs" / "predictions"
EMB_FIGURES_DIR = FIGURES_DIR / "embeddings"
EMB_CHECKPOINT_DIR = CHECKPOINTS_DIR / "embeddings"
EMB_PREDICTIONS_DIR = PREDICTIONS_DIR / "embeddings"

STYLOMETRY = {
    "min_chars": 300,
    "ngram_range": (1, 3),
    "max_features": 5000,
    "min_work_ratio": 0.1,
    "fw_top_k": 60,
    "stat_len": 300,
    "mattr_window": 100,
    "dense_weight": 0.125,
    "tacl_weight": 0.5,
    "distort": False,
    "distort_top": 300,
}

TACL = {
    "min_works": 3,
    "max_per_translator": 300,
}

MAIN_BLOCKS = ("char", "fw", "stat")

CONTROL_FOLDERS = ("T1628", "T1629", "T0334", "T0335")
PAIR = ("Xuanzang", "Yijing")

CLASSIFIER = {
    "C": 3.0,
    "class_weight": "balanced",
    "max_iter": 5000,
    "random_state": 42,
    "seeds": (0, 1, 2, 3, 4),
    "n_splits": 5,
}

C_VALUES = (0.1, 0.3, 1.0, 3.0, 10.0)

MODELS = {
    "svm": {"C": 3.0},
    "lr": {"C": 100.0},
    "rf": {"n_estimators": 300},
    "xgb": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.2},
}

PARALLEL_MIN_COVER = 0.3
MIN_WORK_CHUNKS = 3
COMPARE_DIR = ROOT / "outputs" / "comparison"

VARIANTS = {
    "gốc": {"distort": False},
    "chỉ phong cách": {"distort": True},
}

BOOTSTRAP = {"n": 2000, "seed": 0}
REJECT = {"max_error": 0.03, "min_coverage": 0.5}

SENSITIVITY = {
    "fractions": (0.25, 0.5, 0.75, 1.0),
    "seeds": (0, 1, 2),
    "chunk_sizes": (250, 500, 750, 1000),
}

SEED = 42
DEVICE = None

PROJECT_DIR = ROOT
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_SAVE_PATH = EMB_CHECKPOINT_DIR / "frequency_cmi_L7_lam0p5.pkl"

DATA_FILES = {
    "balanced_train.json": OUTPUT_BALANCE_TRAIN,
    "val.json": OUTPUT_VAL,
    "test.json": OUTPUT_TEST,
    "cmi_documents.csv": EMB_DIR / "cmi_documents.csv",
}

CONTROL_IDS = set(CONTROL_FOLDERS)
CMI_MIN_DF = 5
MIN_DF_UNIGRAM = 5
MIN_DF_BIGRAM = 10
MIN_STRATUM_SIZE = 5
TOPIC_QUANTILE = 0.50
MIN_TOPIC_RATIO = 1.50
FREQ_SCALE = 1000.0
N_POSITIVE_BINS = 3
TOPIC_MIN_TRAIN_DOCS = 10
EPS = 1e-12

MODEL_NAME = "Jihuai/bert-ancient-chinese"
BATCH_SIZE = 32
MAX_LENGTH = 512
LAYER_PICK = 7
SELECTED_LAMBDA = 0.50
PROTECT_FUNCTION_WORDS = True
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
FUNCTION_WORDS = {word for words in CANDIDATES.values() for word in words if len(word) == 1}
