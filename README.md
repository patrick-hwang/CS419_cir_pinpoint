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
├── stage-1-MMRet-large/             # Pipeline Stage 1 (MMRet-large + FAISS, 0.43B params)
│   ├── config.py                    # Hằng số cấu hình (batch_size=128, num_workers=2, Drive paths)
│   ├── utils.py                     # Load MMRet-large qua CLIPModel chuẩn, xử lý ảnh & URL CDN
│   ├── prepare_pinpoint.py          # Tải ảnh PinPoint đa luồng (48 threads) & kiểm tra toàn vẹn
│   ├── indexer.py                   # GalleryIndexer: DataLoader song song, checkpoint shard, FAISS FP32
│   ├── pipeline.py                  # Điều phối trọn gói cuốn chiếu từng shard (chống mất dữ liệu khi Colab reset)
│   ├── run_eval_stage1.py           # Batch inference 7,635 queries & tính mAP@K, Recall@K (K=1,5,10,25,50)
│   ├── query_local.py               # CLI truy xuất lẻ từ gallery.faiss
│   ├── requirements.txt             # Thư viện Python cho Stage 1
│   ├── README.md                    # Hướng dẫn chi tiết Stage 1
│   ├── cache/                       # [gitignored] Chứa gallery.faiss (322 MB) & gallery_meta.json
│   └── eval_results/eval_stage1/    # Kết quả đánh giá thực nghiệm toàn tập PinPoint (7,635 queries)
│
├── stage-2-reranker/                # Pipeline Stage 2 (Qwen3-VL-Reranker-2B, tổng 2.56B <= 4B)
│   ├── config.py                    # Cấu hình 4B guardrail, pixel budget (336px), Drive/NVMe paths
│   ├── prompt_builder.py            # Prompt Prefix KV-Cache + gắn nhãn tường minh <img1>/<img2>
│   ├── pack_dataset_cpu.py          # Pha 1 (CPU): Tải & đóng gói 56,608 ảnh resize 336px
│   ├── rerank_engine.py             # Engine chấm điểm vLLM pooling / HF bf16
│   ├── calibrate_cirr_val.py        # Pha 2A: Đọ sức model & hiệu chuẩn alpha trên CIRR Val (0% leakage)
│   ├── run_stage2_pinpoint.py       # Pha 2B: Rerank full 7,635 x 50 cặp có checkpoint & auto-unassign
│   ├── fuse_and_export.py           # Hậu xử lý 0 CU: xuất bản Pure & Calibrated Fusion
│   ├── colab_ssh_bootstrap.ipynb    # Notebook mở Colab SSH + Watchdog tự ngắt GPU
│   ├── README.md                    # Hướng dẫn chi tiết Stage 2
│   ├── cache/                       # [gitignored] Chứa stage2_images_336.tar (1.05 GB)
│   └── eval_results/                # Kết quả Stage 2 Pure & Calibrated Fusion (7,635 queries)
│
├── docs/
│   └── NEXT_DIRECTIONS.md           # Lộ trình 4 hướng tiếp theo (gồm WeMM-Embedding-2B), tính CUs & hướng dẫn Colab SSH
│
└── web-ui/                          # Giao diện Web phân tích trực quan, Leaderboard & so sánh đa mô hình
    ├── app.py                       # FastAPI server (API tổng quan, lọc query, quản lý & upload mô hình)
    ├── data_loader.py               # Bộ nạp đa mô hình (tự nạp Stage 1 + Stage 2), Subgroups & GitHub Leaderboard
    ├── README.md                    # Hướng dẫn chi tiết Web UI
    └── static/                      # Giao diện Sáng/Tối (Plus Jakarta Sans + Fira Code, Tailwind, Chart.js)
        ├── index.html
        └── app.js
```

*(Ghi chú: Các file nhị phân nặng như `stage-1-MMRet-large/cache/gallery.faiss` (321.1 MB), `gallery_meta.json` (4.6 MB), `stage-2-reranker/cache/stage2_images_336.tar` (1.05 GB) và `web-ui/data/` được bỏ qua trong `.gitignore` để giữ repo nhẹ khi push lên GitHub. Toàn bộ 3 file trong `cache/` đã được lưu công khai trên Hugging Face Dataset tại [**`hdhphat2421/cs419-pinpoint`**](https://huggingface.co/datasets/hdhphat2421/cs419-pinpoint) — trên Colab chỉ cần chạy 1 lệnh sau để kéo về đúng thư mục `cache/`):*

```python
from huggingface_hub import snapshot_download
snapshot_download("hdhphat2421/cs419-pinpoint", repo_type="dataset", local_dir=".")
```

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

### Kết quả thực nghiệm Stage 2 (`Qwen/Qwen3-VL-Reranker-2B` — Tổng `2.56B <= 4B`)

| Mô hình | Tổng tham số | `mAP@1` | `mAP@5` | `mAP@10` | `mAP@50` | `Recall@10` | `Recall@50` | `NegR@10` | `mAP@10_noNeg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage 2 Pure (`Qwen3-VL-Reranker-2B`)** | **2.56B** | 0.2050 | **0.1632** | **0.1487** | **0.1580** | **0.2106** | 0.3218 | 0.1133 | **0.1740** |
| **Stage 2 Calibrated Fusion (`α = 0.50`)** | **2.56B** | **0.2329** | 0.1620 | 0.1463 | 0.1570 | 0.2017 | 0.3218 | 0.1152 | 0.1642 |
| *GitHub: BGE-VL-MLLM-S1 (vượt 4B)* | *~8.0B* | *0.2326* | *0.1508* | *0.1314* | *0.1461* | *0.1796* | *0.3453* | *0.0865* | *0.1409* |

* Cứu thành công **`905 / 1,356` (`66.7%`)** truy vấn cơ hội từ hạng `11–50` lên `Top-10` (trong đó **`228`** câu lên thẳng `Top-1`).
* Xem chi tiết lộ trình các hướng thí nghiệm tiếp theo (bao gồm `WeMM-Embedding-2B` All-in Stage 1) tại [`docs/NEXT_DIRECTIONS.md`](docs/NEXT_DIRECTIONS.md).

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
