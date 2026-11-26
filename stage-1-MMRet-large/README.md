# Stage 1: MMRet-Large Embedding & Resumable FAISS Pipeline (Colab T4 + Google Drive)

Thư mục này chạy **Stage 1** (`JUNJIE99/MMRet-large` + `FAISS IndexFlatIP`) trên **Google Colab T4 (qua SSH)** và lưu toàn bộ checkpoint + FAISS index bền vững trên **Google Drive**.

---

## Cấu trúc file

- **`pipeline.py` (File điều phối chính):** Tự động chạy trọn gói theo từng shard:
  1. Nếu chưa có metadata PinPoint → tự động `git clone` repo `pinterest/pinpoint-dataset`.
  2. Khóa danh sách `target_signatures.json` trên Google Drive để mọi lần chạy sau reset có ranh giới shard giống hệt nhau.
  3. Duyệt từng shard (`5000` ảnh/shard):
     * Nếu shard đã xong trên Google Drive → **bỏ qua ngay** (không tải lại ảnh, không encode lại).
     * Nếu shard chưa xong → chỉ tải các ảnh còn thiếu của shard đó vào `/content/pinpoint_images`, encode bằng `MMRet-large` (`batch_size=128`, `num_workers=2`, `pin_memory=True`), ghi **atomic** (`shard_XXXX.npy` + `shard_XXXX.json`) lên Google Drive, và tùy chọn xóa ảnh tạm (`--cleanup-images`) để tiết kiệm dung lượng đĩa Colab.
  4. Ghép tất cả các shard thành `gallery.faiss` và `gallery_meta.json` (lưu `relative_paths`) trên Google Drive.
- `config.py`: Hằng số cấu hình (`MMRet-large`, `INDEX_BATCH_SIZE=128`, `DEFAULT_NUM_WORKERS=2`, `DEFAULT_CHECKPOINT_EVERY=5000`, `TOP_N_STAGE1=50`, đường dẫn Google Drive).
- `indexer.py`: `GalleryIndexer` — `DataLoader` đọc & preprocess ảnh song song, lưu shard atomic, ghép FAISS index, và `search()`.
- `prepare_pinpoint.py`: Module tải ảnh PinPoint đa luồng từ Pinterest CDN (được `pipeline.py` gọi tự động, cũng có thể chạy lẻ).
- `build_index.py`: CLI chạy lẻ nếu bạn đã có sẵn thư mục ảnh ngoài PinPoint.
- `query_local.py`: CLI test truy xuất trên `gallery.faiss` sau khi build xong.
- `utils.py`: Load `MMRet-large` (kèm fix `position_ids` cho `transformers >= 5.x`), hàm URL CDN PinPoint, đo VRAM.

---

## Luồng chạy trên Colab T4 (qua SSH)

### 1. Mount Google Drive (trong cell notebook Colab) & cài thư viện
```python
from google.colab import drive
drive.mount("/content/drive")
```
Trên terminal SSH:
```bash
cd /content/stage-1-MMRet-large
pip install -r requirements.txt
```

### 2. Chạy pipeline tổng thể (`pipeline.py`)

* **Chạy thử nghiệm nhỏ trước (ví dụ 500 ảnh):**
```bash
python pipeline.py --mode full --max-images 500
```

* **Chạy toàn bộ corpus PinPoint (~109,599 ảnh) — khuyến nghị bật `--cleanup-images`:**
```bash
python pipeline.py --mode full --cleanup-images
```

Mặc định khi Drive đã mount, toàn bộ kết quả được lưu an toàn tại:
`/content/drive/MyDrive/cir_pinpoint/faiss_cache/`
- `target_signatures.json`
- `shards/shard_0000.npy`, `shard_0000.json`, ...
- `gallery.faiss`
- `gallery_meta.json`

### 3. Khi Colab bị reset máy ảo giữa chừng
Chỉ cần mở runtime T4 mới → mount lại Google Drive → chạy lại **đúng lệnh `python pipeline.py --mode full --cleanup-images`**. Pipeline sẽ tự đọc các shard đã xong trên Drive và chỉ tải + encode tiếp các shard còn thiếu.

### 4. Test truy xuất từ FAISS index trên Drive
```bash
python query_local.py \
  --cache-dir /content/drive/MyDrive/cir_pinpoint/faiss_cache \
  --query-images path/to/query.jpg \
  --instruction "Make the background dark at night" \
  --top-n 50
```
