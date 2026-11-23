from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "01_raw"
CATALOGUE_DIR = ROOT / "data" / "02_catalogue"
CHUNKS_DIR = ROOT / "data" / "03_chunks"
MERGED_FILE = CHUNKS_DIR / "chunks_merged.json"
MAPPING_CSV = CATALOGUE_DIR / "final_corpus.csv"
SELECTED_CORPUS = CATALOGUE_DIR / "selected_corpus.csv"

OUTPUT_TRAIN = CHUNKS_DIR / "train.json"
OUTPUT_VAL = CHUNKS_DIR / "val.json"
OUTPUT_TEST = CHUNKS_DIR / "test.json"
OUTPUT_SPLIT_INFO = CHUNKS_DIR / "split_folders.csv"
OUTPUT_BALANCE_TRAIN = CHUNKS_DIR / "balanced_train.json"

EMB = {
    "model_name": "ethanyt/guwenbert-base",
    "max_length": 512,
    "default_idf": 1.0,
}

STYLOMETRY_DIR = ROOT / "data" / "04_stylometry"
TACL_DIR = ROOT / "data" / "05_tacl"
TACL_DIFF_DIR = TACL_DIR / "diff"
TACL_MARKERS = TACL_DIR / "tacl_markers.csv"
FIGURES_DIR = ROOT / "outputs" / "figures"
CHECKPOINTS_DIR = ROOT / "outputs" / "checkpoints"
PREDICTIONS_DIR = ROOT / "outputs" / "predictions"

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
    "mask": False,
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
    "gốc": {"mask": False},
    "che": {"mask": True},
    "chỉ phong cách": {"mask": "distort"},
}

BOOTSTRAP = {"n": 2000, "seed": 0}
REJECT = {"max_error": 0.03, "min_coverage": 0.5}

SENSITIVITY = {
    "fractions": (0.25, 0.5, 0.75, 1.0),
    "seeds": (0, 1, 2),
    "chunk_sizes": (250, 500, 750, 1000),
}
