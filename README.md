# Buddhist Text Data Analysis

Kho lưu trữ nghiên cứu này phân tích văn bản kinh điển Phật giáo bằng chữ Hán cổ để xác định dịch giả, chủ đề và đặc trưng phong cách. Dự án kết hợp ba tầng xử lý:

1. tiền xử lý và chia đoạn văn bản;
2. trích xuất đặc trưng stylometry truyền thống;
3. mã hóa bằng mô hình ngôn ngữ cổ văn và trọng số Soft CMI.

Phần embedding hiện có mô hình `Jihuai/bert-ancient-chinese` được dùng để trích xuất biểu diễn từ hidden layer và huấn luyện LinearSVM. Phần stylometry cung cấp các khối đặc trưng char n-gram, function words, thống kê và TACL để so sánh nhiều mô hình phân loại.

## Mục tiêu

- Phân loại tác phẩm theo dịch giả.
- Phân loại chunk và gom kết quả ở cấp tác phẩm.
- Phân loại/kiểm chứng chủ đề văn bản.
- So sánh baseline embedding với embedding được điều chỉnh bằng Soft CMI.
- Đánh giá nhiễu, chọn lọc dự đoán, độ tin cậy và độ chắc chắn theo tác phẩm.
- Kiểm tra mức đóng góp của từng khối phong cách và tần suất ngôn ngữ.

## Cấu trúc thư mục

```text
Buddhist-Text-Data-Analysis/
├── data/
│   ├── 01_raw/                 # Văn bản CB.txt và thư mục theo mã kinh
│   ├── 02_catalogue/           # Catalogue, metadata và danh sách corpus
│   ├── 03_chunks/              # Chunk, dữ liệu train/val/test
│   ├── 04_stylometry/          # Ma trận sparse và metadata đặc trưng
│   ├── 05_embs/                # Tài liệu CMI và dữ liệu embedding
│   └── 05_tacl/                # Dữ liệu và marker TACL
├── notebooks/                  # Notebook khám phá, thí nghiệm và trực quan
├── src/
│   ├── chunks/                 # Chunking, kiểm tra và chia train/val/test
│   ├── embeddings/             # Soft CMI, encoder, phân loại và đánh giá embedding
│   └── pipeline_stylometry/    # Trích xuất đặc trưng và pipeline stylometry
├── outputs/
│   ├── checkpoints/            # Model đã lưu
│   ├── predictions/            # Dự đoán cấp chunk/tác phẩm
│   ├── comparison/             # Bảng so sánh mô hình
│   └── figures/                # Confusion matrix và biểu đồ
├── utils/
│   ├── config.py               # Đường dẫn và tham số dùng chung
│   └── utils.py                # Hàm nạp dữ liệu/mô hình
├── requirements.txt
└── LICENSE
```

## Yêu cầu môi trường

- Python 3.10+ được khuyến nghị.
- `pip` và môi trường ảo.
- Máy có GPU hỗ trợ CUDA là lựa chọn; pipeline vẫn có thể chạy trên CPU.
- Các thư viện chính: PyTorch, Transformers, scikit-learn, SciPy, pandas, NumPy, XGBoost, joblib, Matplotlib, Seaborn và Jupyter.

## Cài đặt

Từ thư mục gốc của dự án:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Đối với người dùng Windows PowerShell chưa bật execution policy:

```powershell
.venv\Scripts\activate
```

Jupyter:

```powershell
python -m ipykernel install --user --name buddhist-text-analysis
jupyter notebook
```

## Hướng dẫn chạy code nhanh

Tất cả lệnh dưới đây được chạy tại thư mục gốc của repository, ví dụ `D:\project_git\Buddhist-Text-Data-Analysis`.

### Chạy pipeline embedding/Soft CMI

Đảm bảo các file dữ liệu sau đã tồn tại:

- `data/03_chunks/balanced_train.json`
- `data/03_chunks/val.json`
- `data/03_chunks/test.json`
- `data/05_embs/cmi_documents.csv`

Sau đó chạy:

```powershell
python src/embeddings/main.py
```

Pipeline sẽ:

1. nạp dữ liệu train, validation và test;
2. huấn luyện mô hình Soft CMI;
3. so sánh baseline và Soft CMI trên tập validation;
4. đánh giá tập test;
5. lưu mô hình và kết quả vào thư mục `outputs/`.

Để chạy bằng module thay cho đường dẫn:

```powershell
python -m src.embeddings.main
```

### Chạy notebook

```powershell
jupyter notebook
```

Trong giao diện Jupyter, mở:

- `notebooks/04_embedding_experimentv2.ipynb` để thử nghiệm embedding;
- `notebooks/05_stylometry_pipeline.ipynb` để chạy stylometry;
- `notebooks/03_chunking_experiment.ipynb` để thử nghiệm chunking.

Trong VS Code, có thể mở notebook trực tiếp, chọn kernel `.venv` và chạy từng cell.

### Chạy từng bước tiền xử lý

Kiểm tra dữ liệu chunk hiện có:

```powershell
python src/chunks/check.py
python src/chunks/check_similarity.py
```

Tạo lại split train/validation/test:

```powershell
python src/chunks/split.py
```

Tạo file tài liệu CMI:

```powershell
python src/embeddings/build_documents.py `
  --data-root data/01_raw `
  --catalogue data/02_catalogue/final_corpus.csv `
  --out data/05_embs/cmi_documents.csv
```

## Dữ liệu

### Dữ liệu thô

`data/01_raw/` chứa văn bản trong các thư mục theo mã tác phẩm, ví dụ `T0001/`, `T0006-fascicle-1/`. Tệp văn bản được quy ước là `CB.txt`.

`data/02_catalogue/` chứa các file catalogue và mapping metadata. Các trường quan trọng thường gặp gồm:

- `t_id`: mã tác phẩm, ví dụ `T0001`;
- `translator`: dịch giả;
- `topic_group`: nhóm chủ đề;
- `topic_primary`: chủ đề chính;
- `include_core`: có đưa tác phẩm vào corpus lõi hay không;
- `attribution_status`: trạng thái attribution.

Mã tác phẩm được chuẩn hóa thống nhất, ví dụ `T0001-1`, `T0001A` hoặc các suffix số.

### Dữ liệu chunk

Sau bước chunking, dữ liệu được lưu dưới dạng JSON. Mỗi tác phẩm có danh sách chunk:

```json
{
  "folder": "T0001",
  "translator": "Tên dịch giả",
  "topic_group": "Nhóm chủ đề",
  "chunks": [
    {
      "chunk_id": 0,
      "content": "Nội dung chữ Hán..."
    }
  ]
}
```

Các split chính nằm ở:

- `data/03_chunks/train.json`
- `data/03_chunks/val.json`
- `data/03_chunks/test.json`
- `data/03_chunks/balanced_train.json`
- `data/03_chunks/split_folders.csv`

Các tác phẩm được chia theo nhóm/folder; train, validation và test không được trùng mã tác phẩm để giảm leakage.

## Quy trình xử lý

### 1. Chunking văn bản

`src/chunks/chunk.py` đọc các `CB.txt` hợp lệ theo catalogue, chuẩn hóa văn bản, chia cửa sổ trượt và gắn metadata dịch giả.

```powershell
python src/chunks/chunk.py
```

Tham số mặc định được cài trong script:

- kích thước chunk: 500 ký tự;
- tỷ lệ overlap: 10%.

Các file chunk riêng lẻ được lưu trong `data/03_chunks/raw_chunks/`, sau đó hợp nhất thành `chunks_merged.json`.

### 2. Kiểm tra dữ liệu

```powershell
python src/chunks/check.py
python src/chunks/check_similarity.py
```

- `check.py`: thống kê số chunk theo file và dịch giả.
- `check_similarity.py`: kiểm tra mức tương đồng hoặc trùng lặp giữa các đoạn.

### 3. Chia corpus

`src/chunks/split.py` thử nhiều seed để cân bằng số ký tự và số chunk giữa dịch giả ở train/val/test. Mặc định, corpus được chia theo tỷ lệ 60/20/20 và kiểm tra overlap folder.

```powershell
python src/chunks/split.py
```

Kết quả seed tốt nhất, phân bố tác phẩm và thống kê dài ngắn được in ra terminal.

### 4. Stylometry truyền thống

Pipeline trong `src/pipeline_stylometry/` gồm:

- `stylometry/features_char_ngram.py`: char n-gram;
- `stylometry/features_function_words.py`: function words;
- `stylometry/features_statistical.py`: MATTR, độ dài, entropy và thống kê khác;
- `stylometry/features_tacl.py`: marker/đặc trưng TACL;
- `stylometry/feature_extractor.py`: hợp nhất các khối đặc trưng;
- `stylometry/distort.py` và `stylometry/preprocess.py`: tiền xử lý và biến thể thử nghiệm;
- `classifier/classifier.py`: LinearSVC, Logistic Regression, Random Forest và XGBoost;
- `evaluation/`: baseline, so sánh, robustness, sensitivity, significance và kiểm tra nhầm lẫn.

Ma trận đặc trưng và metadata được lưu trong `data/04_stylometry/`:

```text
X_train.npz       X_val.npz       X_test.npz       X_control.npz
meta_train.csv    meta_val.csv    meta_test.csv    meta_control.csv
feature_names.json
config.json
extractor.joblib
```

Pipeline này chủ yếu được điều khiển qua `notebooks/05_stylometry_pipeline.ipynb`.

### 5. Xây dựng tài liệu CMI

`src/embeddings/build_documents.py` hỗ trợ gộp văn bản toàn tác phẩm thành một dòng CSV:

```powershell
python src/embeddings/build_documents.py `
  --data-root data/01_raw `
  --catalogue data/02_catalogue/final_corpus.csv `
  --out data/05_embs/cmi_documents.csv
```

Hoặc truyền metadata thủ công:

```powershell
python src/embeddings/build_documents.py `
  --data-root data/01_raw `
  --meta data/02_catalogue/final_corpus.csv `
  --out data/05_embs/cmi_documents.csv `
  --missing-meta drop
```

Script kiểm tra mã tác phẩm trùng lặp, metadata thiếu, văn bản quá ngắn và metadata không có văn bản tương ứng.

### 6. Soft CMI embedding

Chạy pipeline embedding hoàn chỉnh:

```powershell
python src/embeddings/main.py
```

Luồng `main.py` thực hiện:

1. nạp train/val/test và loại bốn tác phẩm đối chứng;
2. nạp mô hình `Jihuai/bert-ancient-chinese`;
3. dùng hidden state tại layer 7;
4. tính unigram/bigram CMI từ tập train;
5. tính IDF và Soft CMI với bảo vệ function words;
6. huấn luyện LinearSVM cho dịch giả;
7. huấn luyện mô hình phụ cho chủ đề;
8. gom dự đoán chunk thành dự đoán tác phẩm;
9. so sánh baseline λ = 0 với Soft CMI λ = 0.5;
10. đánh giá trên validation và test;
11. lưu model, CSV, hình và config.

Các tham số chính nằm trong `utils/config.py`:

```text
MODEL_NAME / EMB model: Jihuai/bert-ancient-chinese
LAYER_PICK: 7
SELECTED_LAMBDA: 0.50
BATCH_SIZE: 32
MAX_LENGTH: 512
SEED: 42
CMI_MIN_DF: 5
CONTROL_IDS: T1628, T1629, T0334, T0335
```

Soft CMI tính điểm cho unigram/bigram cổ văn, lọc theo document frequency và giảm ảnh hưởng của function words. Điểm Soft CMI được kết hợp với hidden embedding để tạo vector chunk.

## Kết quả đầu ra

Sau khi chạy embedding pipeline, kết quả thường nằm tại:

```text
outputs/checkpoints/embeddings/
outputs/predictions/embeddings/
outputs/figures/embeddings/
outputs/comparison/embeddings/
```

Các loại file gồm:

- model và cache encoder;
- dự đoán chunk;
- dự đoán theo tác phẩm;
- margin và high-confidence errors;
- tác phẩm được nhận/từ chối trong selective prediction;
- confusion matrix;
- scatter accuracy theo tác phẩm;
- so sánh baseline và Soft CMI;
- config của lần chạy.

File checkpoint mặc định:

```text
outputs/checkpoints/embeddings/frequency_cmi_L7_lam0p5.pkl
```

## Notebook

- `01_dataset_overview.ipynb`: tổng quan corpus.
- `02_dataset_statistics.ipynb`: thống kê dữ liệu.
- `03_chunking_experiment.ipynb`: thử nghiệm chunk.
- `04_embedding_experiment.ipynb` và `04_embedding_experimentv2.ipynb`: thí nghiệm embedding.
- `05_stylometry_pipeline.ipynb`: pipeline stylometry đầy đủ.
- `06_preprocessing.ipynb`: tiền xử lý.
- `07_sampling.ipynb`: lấy mẫu và cân bằng dữ liệu.
- `plot_results.ipynb`: tổng hợp hình trực quan.

Mở notebook bằng Jupyter hoặc VS Code:

```powershell
jupyter notebook
```

## Tái lập thí nghiệm

- Cố định seed trong `utils/config.py`.
- Luôn chạy thử nghiệm trên cùng split folder trong `split_folders.csv`.
- Tính CMI và IDF chỉ trên tập train để tránh leakage.
- Giữ nguyên cấu hình checkpoint: model, hidden layer, lambda, max length và danh sách tác phẩm loại trừ.
- Kiểm tra train/validation/test disjoint bằng `load_all_splits()`.

## Ghi chú

- Một số script trong thư mục `src/chunks/` chứa đường dẫn cục bộ cho Windows hoặc tiến trình nguyên thủy. Nếu chạy ở môi trường khác, cần cập nhật đường dẫn tương ứng trong `utils/config.py` hoặc hàm gọi script.
- Dự án đọc dữ liệu lớn và mô hình Hugging Face; lần chạy đầu có thể cần tải mô hình hoặc dữ liệu và chiếm dung lượng bộ nhớ đáng kể.
- Thư mục `data/` có thể chứa dữ liệu nghiên cứu; tách dữ liệu nhạy cảm hoặc dữ liệu chưa cấp phép trước khi công khai repository.
- Một số notebook dựa trên kết quả đã sinh; nên xem lại các ô khởi tạo pipeline trước khi chạy lại từ đầu.

## Giấy phép

Dự án sử dụng [MIT License](LICENSE), cho phép sử dụng, sao chép, sửa đổi, hợp nhất, xuất bản, phân phối, cấp phép lại và bán bản sao của phần mềm.

Điều kiện bắt buộc là giữ nguyên thông báo bản quyền và nội dung MIT License trong các bản sao hoặc phần đáng kể của phần mềm.

Phần mềm được cung cấp "nguyên trạng", không kèm bảo đảm. Dữ liệu nghiên cứu trong repository cần được kiểm tra riêng về quyền sử dụng và điều kiện phân phối.
