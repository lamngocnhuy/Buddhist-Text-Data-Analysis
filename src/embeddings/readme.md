### Luồng hoạt động

1. `main.py`
   - Cài seed để tái lập kết quả.
   - Nạp dữ liệu train, VAL và TEST.
   - Tính CMI và IDF chỉ từ tập train.
   - So sánh baseline (λ = 0) với Soft CMI trên VAL.
   - Đánh giá cấu hình Soft CMI đã chọn trên TEST.
   - Phân tích biên dự đoán theo tác phẩm, lỗi có độ tin cậy cao và từ chối dự đoán.
   - Xuất metric, CSV, hình ảnh và checkpoint.

2. `data_loader.py`
   - Nạp `balanced_train.json`, `val.json`, `test.json`.
   - Nạp `cmi_documents.csv`.
   - Chuyển dữ liệu dạng tác phẩm sang từng chunk.
   - Chuẩn hóa mã tác phẩm thành `Txxxx`.
   - Loại bỏ bốn tác phẩm đối chứng.
   - Kiểm tra schema dữ liệu, không giao nhau giữa các split và metadata CMI.

3. `cmi.py`
   - Trích unigram và bigram cổ văn.
   - Tính CMI có xét tần suất, cùng độ bao phủ theo từng tầng.
   - Lọc ứng viên theo document frequency riêng cho unigram và bigram.
   - Loại function words khỏi trọng số soft CMI.
   - Tạo hai bảng điểm:
     - `uni_soft`: unigram
     - `bi_soft`: bigram
   - Những token có khả năng phân biệt dịch giả cao sẽ được giảm/trọng số khác trong embedding.

4. `encoder.py`
   - Dùng mô hình `Jihuai/bert-ancient-chinese`.
   - Chạy BERT ở tầng hidden layer thứ 7.
   - Tính IDF cho các chunk từ tập train.
   - Kết hợp:
     - hidden embedding
     - IDF
     - soft CMI
     - attention mask
   - Tạo vector đại diện cho từng chunk; cache được khóa theo dữ liệu và cấu hình encoder.

5. `classifier.py`
   - Huấn luyện LinearSVM phân loại dịch giả.
   - Huấn luyện thêm LinearSVM phân loại chủ đề.
   - Gom dự đoán chunk theo tác phẩm bằng trung bình điểm.
   - Tạo kết quả ở hai cấp:
     - Chunk-level
     - Document/work-level
   - Lưu và load model bằng `joblib`.
   - Hỗ trợ bundle mới `lam` và bundle cũ `lambda`, đồng thời kiểm tra tính tương thích encoder.

6. `metrics.py`
   - Tính accuracy và macro-F1.
   - In classification report.
   - Đánh giá mức chunk và tác phẩm.
   - Có hàm LOTO để kiểm tra hiệu ứng chủ đề.

7. `plots.py`
   - Vẽ ma trận nhầm lẫn chunk-level.
   - Vẽ ma trận nhầm lẫn document-level.
   - Vẽ scatter độ chính xác chunk theo từng dịch giả:
     - chấm xanh: đoán đúng cấp tác phẩm
     - chấm đỏ: đoán sai cấp tác phẩm
     - trục X: tỷ lệ chunk đoán đúng

## Dữ liệu đầu vào

- `balanced_train.json`
- `val.json`
- `test.json`
- `cmi_documents.csv`
- `frequency_cmi_L7_lam0p5.pkl`

## Kết quả được tạo

- Checkpoint model: `outputs/checkpoints/embeddings/frequency_cmi_L7_lam0p5.pkl`
- CSV dự đoán VAL/TEST: `outputs/predictions/embeddings/`
- Bảng biên, lỗi tự tin cao, tác phẩm được nhận/từ chối: `outputs/predictions/embeddings/`
- Hình ma trận nhầm lẫn và scatter theo tác phẩm: `outputs/figures/embeddings/`
- So sánh VAL và kết quả TEST: `outputs/comparison/embeddings/`
- File dự đoán văn bản mới được in ra terminal.
