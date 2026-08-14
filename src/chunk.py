from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from pathlib import Path
import os
import json

ROOT = Path(r"D:\project_git\Buddhist-Text-Data-Analysis")
if Path.cwd() != ROOT:
    os.chdir(ROOT)

RAW_DIR = ROOT / "data/01_raw"
OUTPUT_DIR = ROOT / "data/04_chunks"
MERGED_OUT = ROOT / "data/all_chunks_merged.json"


def process_txt_file(txt_path: Path):
    loader = TextLoader(str(txt_path), encoding="utf-8")
    docs = loader.load() 
    chunks = CharacterTextSplitter(chunk_size=750, chunk_overlap=100).split_documents(docs)
    # chunks = CharacterTextSplitter(separator="。",chunk_size=750, chunk_overlap=100).split_documents(docs)

    relative_path = txt_path.relative_to(RAW_DIR)
    output_folder = OUTPUT_DIR / relative_path.parent
    output_folder.mkdir(parents=True, exist_ok=True) 

    output_path = output_folder / f"{txt_path.stem}_chunks.json"
    data = [{"content": c.page_content, "metadata": c.metadata} for c in chunks]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def process_all_cb_files():
    cb_files = [p for p in RAW_DIR.rglob("*.txt") if p.name == "CB.txt"] 
    if not cb_files:
        print(f"Không tìm thấy file CB.txt nào trong {RAW_DIR}")
        return
    for cb_path in cb_files:
        process_txt_file(cb_path)


def merge_all_chunks():
    merged = []
    for chunk_file in OUTPUT_DIR.rglob("CB_chunks.json"):
        folder_name = chunk_file.parent.name
        with open(chunk_file, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        merged.append({
            "folder": folder_name,
            "chunks": chunks
        })

    with open(MERGED_OUT, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    process_all_cb_files()   
    merge_all_chunks()