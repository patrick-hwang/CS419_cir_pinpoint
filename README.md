# PinPoint Zero-Shot Composed Image Retrieval (ZS-CIR)

Dự án xây dựng, đánh giá và phân tích trực quan hệ thống **Zero-Shot Composed Image Retrieval (ZS-CIR)** trên bộ benchmark **PinPoint (CVPR 2026)** trong giới hạn ngân sách tổng tham số **$\le 4\text{B}$**.

---

## 1. Giới thiệu bài toán & Benchmark PinPoint

Trong bài toán **Composed Image Retrieval (CIR)**, truy vấn đầu vào gồm **1 hoặc nhiều ảnh tham chiếu** kết hợp với **1 câu lệnh chỉnh sửa (instruction)** bằng ngôn ngữ tự nhiên (ví dụ: *"Giữ kiểu dáng ghế này nhưng đổi sang chất liệu gỗ mộc tối màu"*) để tìm ảnh đích phù hợp trong kho ảnh lớn.

**Điểm đặc trưng của bộ dữ liệu PinPoint (`pinpoint_licensed`):**
* **Quy mô:** `7,635` truy vấn đánh giá trên kho **`109,599` ảnh corpus** (Pinterest CDN).
* **Đa đáp án (Multi-answer):** Trung bình **~9.1 đáp án đúng (`positive_candidates`)** cho mỗi truy vấn.
* **Bẫy nhiễu tường minh (`Explicit Hard Negatives`):** Trung bình **~32.8 ảnh gây nhiễu (`negative_candidates`)** rất giống ảnh gốc nhưng sai yêu cầu sửa đổi, dùng để đo tỷ lệ dương tính giả (`NegRecall@K`).
* **Truy vấn đa ảnh (`Multi-Image`, 13.4%):** Kết hợp thuộc tính từ 2 ảnh tham chiếu cùng lúc.
* **Độ nhạy ngôn ngữ (`Paraphrases`):** Mỗi ý định tìm kiếm có **6 cách diễn đạt khác nhau** để kiểm tra tính ổn định của mô hình.

---

## 2. Cấu trúc thư mục Repository

```text
CS419_cir_pinpoint/
├── README.md                        # Tài liệu tổng quan dự án (file này)
├── .gitignore                       # Lọc file cache, FAISS binary, ảnh tải về & dữ liệu runtime
├── .gitattributes
│
├── references/                      # Tài liệu tham khảo & đề bài môn học
│   ├── CS419-Project-Description.pdf
│   └── Mahadev_PinPoint_..._paper.pdf   # Bài báo gốc PinPoint (CVPR 2026)
│
├── stage-1-MMRet-large/             # Pipeline Stage 1 (MMRet-large + FAISS) tối ưu cho Colab T4 + Drive
│   ├── config.py                    # Hằng số cấu hình (batch_size=128, num_workers=2, Drive paths)
│   ├── utils.py                     # Load MMRet-large qua CLIPModel chuẩn, xử lý ảnh & URL CDN
│   ├── prepare_pinpoint.py          # Tải ảnh PinPoint đa luồng (48 threads) & kiểm tra toàn vẹn
│   ├── indexer.py                   # GalleryIndexer: DataLoader song song, checkpoint shard, FAISS FP32
│   ├── pipeline.py                  # Điều phối trọn gói cuốn chiếu từng shard (chống mất dữ liệu khi Colab reset)
│   ├── run_eval_stage1.py           # Batch inference 7,635 queries & tính mAP@K, Recall@K (K=1,5,10,25,50)
│   ├── query_local.py               # CLI truy xuất lẻ từ gallery.faiss
│   ├── requirements.txt             # Thư viện Python cho Stage 1
│   ├── README.md                    # Hướng dẫn chi tiết Stage 1
│   └── eval_results/eval_stage1/    # Kết quả đánh giá thực nghiệm toàn tập PinPoint (7,635 queries)
│
└── web-ui/                          # Giao diện Web phân tích trực quan & so sánh đa mô hình
    ├── app.py                       # FastAPI server (API tổng quan, lọc query, quản lý & upload mô hình)
    ├── data_loader.py               # Bộ nạp đa mô hình, chấm điểm tự động & đối chiếu Ground Truth
    ├── README.md                    # Hướng dẫn chi tiết Web UI
    └── static/                      # Giao diện Sáng/Tối (Plus Jakarta Sans + Fira Code, Tailwind, Chart.js)
        ├── index.html
        └── app.js
```

*(Ghi chú: Thư mục `web-ui/data/` chứa `pinpoint_licensed.parquet`, `metrics.csv` và các mô hình upload thêm sẽ được tự động tạo/tải về trong lần chạy đầu tiên và được bỏ qua trong `.gitignore`).*

---

## 3. Kết quả thực nghiệm Stage 1 (`JUNJIE99/MMRet-large` trên toàn bộ Corpus)

* **Kho ảnh đã index:** `109,597 / 109,600` ảnh hợp lệ (`768` chiều, chuẩn hóa L2, `FAISS IndexFlatIP` FP32 — `322 MB`).
* **Thời gian chạy trên Colab T4:** ~35.7 phút cho toàn bộ quá trình tải & index 22 shards; **35.2 giây** cho batch inference toàn bộ `7,635` truy vấn.

| Split | Queries | `mAP@1` | `mAP@5` | `mAP@10` | `mAP@25` | `mAP@50` | `Recall@1` | `Recall@5` | `Recall@10` | `Recall@25` | `Recall@50` | `NegR@10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (Ours)** | 7,635 | **0.1855** | **0.1229** | **0.1104** | **0.1167** | **0.1258** | **0.0279** | **0.1031** | **0.1608** | **0.2501** | **0.3218** | 0.1019 |
| *GitHub Baseline* | 7,635 | *0.1842* | *0.1231* | *0.1104* | *—* | *0.1261* | *0.0282* | *0.1029* | *0.1598* | *—* | *0.3217* | *0.1011* |
| **SINGLE** | 6,740 | 0.2010 | 0.1348 | 0.1216 | 0.1286 | 0.1385 | 0.0306 | 0.1132 | 0.1763 | 0.2744 | 0.3522 | 0.1041 |
| **MULTI** | 895 | 0.0682 | 0.0334 | 0.0268 | 0.0273 | 0.0298 | 0.0078 | 0.0271 | 0.0438 | 0.0675 | 0.0924 | 0.0853 |

> Kết quả `MMRet-large` của dự án tái lập chính xác tuyệt đối mốc chuẩn `bge_vl_clip_large_retrieval_results_licensed` (`mAP@10 = 0.1104`) trên GitHub của Pinterest, đồng thời mở ra **1,356 truy vấn cơ hội** (`Recall@10 = 0` nhưng `Recall@50 > 0`) cho giai đoạn Reranking (Stage 2).

---

## 4. Hướng dẫn chạy nhanh (Quickstart)

### A. Mở Giao diện Web Phân tích & So sánh Mô hình (Trên máy cá nhân)
Không cần GPU hay tải 109k ảnh về máy (ảnh được tải trực tiếp từ Pinterest CDN):
```bash
cd web-ui
pip install fastapi uvicorn pandas pyarrow requests
python app.py
```
Mở trình duyệt tại **http://127.0.0.1:8000**.

### B. Build lại FAISS Index hoặc Đánh giá Stage 1 (Trên Colab T4 + Google Drive)
```bash
cd /content/stage-1-MMRet-large
pip install -r requirements.txt

# 1. Tải ảnh & build FAISS index cuốn chiếu từng shard 5,000 ảnh lên Google Drive
python pipeline.py --mode full --cleanup-images

# 2. Chạy inference toàn bộ 7,635 queries & xuất bảng điểm mAP@K, Recall@K
python run_eval_stage1.py
```

---

## 5. Tích hợp Kết quả từ Mô hình Mới vào Web UI

Bạn có thể đưa kết quả của bất kỳ mô hình nào (ví dụ: `Stage 2 Qwen2-VL Reranker`, `MagicLens`, `SigLIP2`...) vào Web UI theo 1 trong 2 cách:
1. **Upload trực tiếp trên Web UI:** Vào mục **`Mô hình & Hướng dẫn`** → kéo thả file `.json`.
2. **Đặt file vào thư mục:** Copy file `<ten_model>.json` vào `web-ui/data/models/` rồi bấm `Quét lại thư mục` trên Web UI.

**Chuẩn định dạng file `.json` (tương thích 100% với `evaluate.py` của PinPoint):**
```json
{
  "00001": {
    "retrieved_items": [
      "afd9ded10f1efd368cd8294da0bb34ce",
      "7c82a190bc34e21a9087fedcba123456"
    ],
    "scores": [0.8412, 0.8190]
  },
  "00002": {
    "retrieved_items": ["..."]
  }
}
```
* Khóa ngoài là `query_id` dạng 5 chữ số (`"00001"` đến `"07635"`, hoặc `"query_00001"` đều được tự động chuẩn hóa).
* `retrieved_items`: Danh sách tối đa 50 mã `signature` sắp xếp giảm dần theo độ liên quan.
* `scores` *(tùy chọn)*: Điểm số tương ứng của từng ứng viên. Web UI sẽ tự động chấm toàn bộ `mAP@{1,5,10,25,50}`, `Recall@{1,5,10,25,50}`, `NegRecall@10` và lưu cache chỉ trong ~1.5 giây.
