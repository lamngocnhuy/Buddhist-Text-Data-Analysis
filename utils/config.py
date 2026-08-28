from pathlib import Path
from transformers import AutoModel, AutoTokenizer
ROOT = Path(__file__).resolve().parents[1]  

RAW_DIR = ROOT / "data" / "01_raw"
CATALOGUE_DIR = ROOT / "data" / "02_catalogue"
CHUNKS_DIR = ROOT / "data" / "03_chunks"
MERGED_FILE = ROOT / "data" / "all_chunks_merged.json"
SELECTED_CORPUS = ROOT / "data" / "02_catalogue" / "selected_corpus.csv"

OUTPUT_TRAIN = ROOT / "data"  / "train.json"
OUTPUT_TEST = ROOT / "data"  / "test.json"
OUTPUT_SPLIT_INFO = ROOT / "data" / "split_folders.csv"


EMB = {
    'model_name': 'ethanyt/guwenbert-base',
    'max_length': '512',
    'default_idf': 1.0
}
MODEL = AutoModel.from_pretrained(EMB['model_name'])
TOKENIZER = AutoTokenizer.from_pretrained(EMB['model_name'])
