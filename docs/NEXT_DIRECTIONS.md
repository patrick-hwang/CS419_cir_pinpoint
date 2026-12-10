# Lộ Trình Các Hướng Thí Nghiệm Tiếp Theo — PinPoint ZS-CIR ($\le 4\text{B}$ Tham Số)

Tài liệu này là **cẩm nang kỹ thuật tự đủ thông tin** dành cho bạn (và trợ lý **Antigravity** sử dụng gói **Google AI Ultra**) để hiểu nhanh bài toán, nắm được những gì đã làm trong repo, và chạy tiếp các hướng thí nghiệm mới trên từng phiên Google Colab độc lập.

---

## 1. Tổng Quan Nhanh (1 Phút): Bài Toán & Kiến Trúc Hiện Có

### 1.1. Bài toán PinPoint Composed Image Retrieval (CIR) là gì?
- **Đầu vào:** `1` hoặc `2` ảnh gốc (`query_image_signature`, `query_image_signature2`) + `1` câu lệnh chỉnh sửa bằng tiếng Anh (ví dụ: *"Change the dress color to red"* hoặc *"Keep `<img1>` style with `<img2>` color palette"*).
- **Đầu ra:** Danh sách **Top-50** ảnh phù hợp nhất trong kho **`109,597` ảnh** (Pinterest CDN), sắp xếp giảm dần theo độ liên quan.
- **Quy mô tập đánh giá (`pinpoint_licensed.parquet`):** `7,635` truy vấn (`6,740` câu 1 ảnh + `895` câu 2 ảnh `<img1>/<img2>`). Mỗi câu có trung bình `9.1` đáp án đúng và `32.8` **bẫy nhiễu tường minh (`Hard Negatives`)** — những ảnh rất giống ảnh gốc nhưng làm sai yêu cầu chỉnh sửa.
- **2 luật bắt buộc của môn CS419:**
  1. Tổng tham số của tất cả mô hình neural trong pipeline **$\le 4.00\text{B}$ (`4,000,000,000`)**.
  2. **Zero-Shot:** Không được train hay tinh chỉnh siêu tham số trực tiếp trên nhãn của `pinpoint_licensed`. Mọi bước chọn ngưỡng/trọng số phải chạy trên tập độc lập (như **CIRR Public Val**).

### 1.2. Trong repo hiện tại đã có gì?
Repo hiện đang vận hành kiến trúc **2 giai đoạn (tổng `2.56B ≤ 4.00B`)**:
1. **Stage 1 (`stage-1-MMRet-large/`, `0.43B` params):** Dùng `JUNJIE99/MMRet-large` mã hóa toàn bộ `109,597` ảnh thành vector `768` chiều lưu trong FAISS (`gallery.faiss`), rồi lấy ra **Top-50 ứng viên** cho mỗi truy vấn.
   - *Điểm yếu:* Với câu 2 ảnh (`Multi-Image`), Stage 1 chỉ cộng trung bình 2 vector ảnh nên `Recall@50` chỉ đạt `9.24%`.
2. **Stage 2 (`stage-2-reranker/`, `2.13B` params):** Dùng `Qwen/Qwen3-VL-Reranker-2B` đọc trực tiếp `[Ảnh gốc + Câu lệnh + Ảnh ứng viên]` cho từng ứng viên trong Top-50 để chấm lại xác suất phù hợp và sắp xếp lại thứ hạng.
   - *Điểm yếu:* Dù đã cứu được `905 / 1,356` câu cơ hội vào Top-10 (`mAP@10_noNeg = 0.1740`), mô hình vẫn hay bị lừa bởi bẫy nhiễu quá giống ảnh gốc (`NegRecall@10 = 11.33%`), kéo `mAP@10` xuống `0.1487`.

| Hệ thống đã có trong Repo | Tổng tham số | `mAP@1` | `mAP@5` | **`mAP@10`** | `mAP@50` | `Recall@10` | `Recall@50` | `NegR@10 ↓` | `mAP@10_noNeg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage 1 (`MMRet-large`)** | `0.43B` | 0.1855 | 0.1229 | **0.1104** | 0.1258 | 0.1608 | 0.3218 | 0.1019 | 0.1201 |
| **Stage 2 Pure (`MMRet + Qwen3-VL-Reranker-2B`)** | `2.56B` | 0.2050 | 0.1632 | **0.1487** | 0.1580 | 0.2106 | 0.3218 | 0.1133 | **0.1740** |
| **Stage 2 Calibrated Fusion (`α = 0.50`)** | `2.56B` | **0.2329** | 0.1620 | **0.1463** | 0.1570 | 0.2017 | 0.3218 | 0.1152 | 0.1642 |

---

## 2. Chi Tiết Các Hướng Thí Nghiệm Tiếp Theo

> **Nguyên tắc chọn phần cứng tối ưu:** Luôn ưu tiên cấu hình tốn **ít Compute Units (CUs) nhất**; nếu CUs tương đương nhau thì chọn GPU nhanh hơn. Gói **Google AI Ultra** (~`2,000 CUs/tháng`, mở khóa `L4`, `A100`, `H100` và chạy nền 24h) đủ chạy tất cả hướng dưới đây mà chỉ tốn `< 0.3%` hạn mức tháng.

---

### Hướng 1 (Ưu Tiên Số 1): All-In Stage 1 Với `tencent/WeMM-Embedding-2B` (Bỏ Stage 2)

#### 1. Ý tưởng cốt lõi
Thay vì dùng `MMRet-large (0.43B)` + `Qwen3-VL-Reranker-2B (2.13B)`, ta dồn toàn bộ ngân sách vào **1 mô hình Multimodal Embedding thế hệ mới duy nhất**: **`tencent/WeMM-Embedding-2B`** (`~2.72B` params, backbone `Qwen3.5` + Vision Tower) để làm **All-in Stage 1** và **bỏ hoàn toàn Stage 2**.
- `WeMM-Embedding-2B` hỗ trợ **native interleaved multimodal** (nhận trực tiếp `[Ảnh 1, Ảnh 2, Câu lệnh]` trong cùng 1 prompt) → giải quyết tận gốc điểm yếu `Multi-Image` của `MMRet-large` ngay tại Stage 1.
- Xuất vector **`2048` chiều** chuẩn hóa L2, hỗ trợ **Matryoshka Representation (`64/128/256/512/1024/2048`)** nên có thể cắt thử các chiều nhỏ hơn ở `0 CU` mà không cần encode lại.
- *(Lưu ý: Không thể ghép thêm `Qwen3-VL-Reranker-2B` sau `WeMM-Embedding-2B` vì `2.72B + 2.13B = 4.85B > 4.00B`).*

#### 2. Sơ đồ Pipeline (PlantUML)
```plantuml
@startuml
top to bottom direction
skinparam shadowing false
skinparam roundcorner 10
skinparam defaultFontName "Segoe UI"
skinparam packageStyle rectangle
skinparam nodesep 25
skinparam ranksep 30

package "1. Chuan bi Metadata (0 CU)" #F8FAFC {
  [pinpoint-dataset\n(109,600 corpus + 7,635 queries)] as META
}

package "2. GPU A100-40GB / L4 (bf16 + FlashAttn-2)" #EEF2FF {
  [Tai anh theo shard 5,000 anh\n(48 threads -> /content/tmp_imgs)] as DL
  [tencent/WeMM-Embedding-2B\n(~2.72B params, 2048-d L2)] as WEMM
  database "Google Drive Shards\n(22 x shard_XXXX.npy)" as SHARDS
  database "gallery_wemm_2048.faiss\n(IndexFlatIP FP32, ~898 MB)" as FAISS
  [Encode 7,635 Interleaved Queries\n(<img1>, <img2> + Instruction)] as QENC
  [FAISS Batched Search\n(Top-50, < 2s)] as SEARCH
}

package "3. Hau xu ly & Danh gia (0 CU)" #ECFDF5 {
  [Xuat top50.json +\nmetrics_summary.json] as OUT
  [Matryoshka Slicing\n(1024-d / 512-d / 256-d)] as MAT
}

META --> DL
DL --> WEMM : "Anh corpus\n(xoa tam sau moi shard)"
WEMM --> SHARDS : "Checkpoint\n5,000 anh"
SHARDS --> FAISS : "Ghep 22 shards"
META --> QENC : "1,237 anh query\n+ 7,635 texts"
WEMM --> QENC
FAISS --> SEARCH
QENC --> SEARCH
SEARCH --> OUT
SHARDS --> MAT : "Cat chieu\n& re-eval 0 CU"
@enduml
```

#### 3. Cách thực hiện từng bước
1. **Tải metadata (không cần file FAISS hay tar cũ của Stage 1/2):** Clone `https://github.com/pinterest/pinpoint-dataset.git` để lấy danh sách `109,600` ảnh corpus và `pinpoint_licensed.parquet`. Cài `transformers>=4.51.0`, `qwen-vl-utils`, `faiss-cpu`, `accelerate`.
2. **Encode corpus theo 22 shards (`5,000` ảnh/shard):**
   - Mỗi shard tải `5,000` ảnh từ Pinterest CDN (`https://i.pinimg.com/736x/{s[:2]}/{s[2:4]}/{s[4:6]}/{s}.jpg`) bằng 48 threads vào `/content/tmp_imgs/`.
   - Encode qua `tencent/WeMM-Embedding-2B` (`dtype=torch.bfloat16`, `model.embedding(**inputs)`) ra vector `2048` chiều chuẩn hóa L2.
   - Lưu `shard_XXXX.npy` + `shard_XXXX.json` lên `/content/drive/MyDrive/cir_pinpoint/exp_wemm_2b/shards/`, xóa `/content/tmp_imgs/` để tiết kiệm đĩa. Nếu Colab reset, chạy lại sẽ tự bỏ qua các shard đã xong.
3. **Ghép FAISS & Truy vấn 7,635 câu:**
   - Ghép 22 shards thành `gallery_wemm_2048.faiss` (`IndexFlatIP`, ~`898 MB`).
   - Tải `1,237` ảnh query duy nhất, đưa `[Ảnh 1, (Ảnh 2), Câu lệnh]` vào `processor.apply_chat_template` rồi lấy `model.embedding(**inputs)` cho `7,635` queries.
   - Chạy `index.search(query_vecs, 50)` và xuất bộ file kết quả theo chuẩn ở Mục 3.
4. **Thử nghiệm Matryoshka (`0 CU`):** Cắt `vecs[:, :1024]`, `vecs[:, :512]`, `vecs[:, :256]` từ các shard `2048-d` đã lưu, chuẩn hóa L2 lại và chấm điểm để xem mức đánh đổi giữa dung lượng và `mAP@10`.

#### 4. Tham số, Thời gian & CUs (Google AI Ultra)
| Cấu hình GPU | Tổng tham số | Thời gian ước tính (109.6k ảnh + 7.6k queries) | Burn rate | Tổng CUs |
|---|---|---:|---:|---:|
| **A100-40GB** *(Khuyên dùng)* | `~2.72B ≤ 4B` | **~28 – 38 phút** (`bf16` + FlashAttn-2) | ~5.5–6.5 CU/hr | **`~2.6 – 4.1 CUs`** |
| **L4 (24GB VRAM)** | `~2.72B ≤ 4B` | **~75 – 105 phút** (`bf16`, `batch=64`) | ~2.33 CU/hr | **`~2.9 – 4.1 CUs`** |

---

### Hướng 2 (Hiệu Quả Kỳ Vọng Cao Nhất Từ Nền Stage 1+2): Hard-Negative Verification Pass Trên Top-15

#### 1. Ý tưởng cốt lõi
Trên kết quả Stage 2 hiện có, mô hình đã đưa đúng nhiều ảnh vào Top-10 (`mAP@10_noNeg = 0.1740`) nhưng vẫn bị bẫy nhiễu giống ảnh gốc kéo tụt điểm xuống `0.1487`. Hướng này giữ nguyên Stage 1 + Stage 2 đã chạy, chỉ chạy thêm **1 lượt kiểm tra vi phạm ràng buộc** (*"Ảnh ứng viên có vi phạm yêu cầu sửa đổi hay điều kiện loại trừ nào không?"*) cho **15 ứng viên đứng đầu** mỗi query để đẩy bẫy nhiễu ra khỏi Top-10.

#### 2. Sơ đồ Pipeline (PlantUML)
```plantuml
@startuml
top to bottom direction
skinparam shadowing false
skinparam roundcorner 10
skinparam defaultFontName "Segoe UI"
skinparam packageStyle rectangle
skinparam nodesep 25
skinparam ranksep 28

package "1. Dau vao co san (tu Git & HF/Drive)" #F8FAFC {
  database "raw_stage2_top50.parquet\n(da co trong repo Git)" as RAW
  database "stage2_images_336.tar\n(56,608 anh da resize)" as TAR
}

package "2. GPU A100-40GB / L4 (vLLM Prefix-Cache)" #EEF2FF {
  [Giai nen ra NVMe /content/\n& Loc Top-15 moi query] as TOP15
  [Sap xep theo cum Anh goc\n(toi da KV-Cache)] as SORT
  [Qwen3-VL-Reranker-2B / Instruct-2B\nPrompt hoi nguoc VI PHAM rang buoc] as VERIFY
  [Tinh P_violate = sigmoid(yes - no)\nS_new = S_stage2 - beta * P_violate] as SCORE
}

package "3. Ket qua" #ECFDF5 {
  [Sap xep lai Top-50\n-> top50.json + metrics_summary.json] as OUT
}

RAW --> TOP15
TAR --> TOP15
TOP15 --> SORT
SORT --> VERIFY
VERIFY --> SCORE
SCORE --> OUT
@enduml
```

#### 3. Cách thực hiện từng bước
1. **Nạp dữ liệu sẵn có:** Đọc `stage-2-reranker/eval_results/raw_stage2_top50.parquet` và giải nén `stage2_images_336.tar` vào `/content/stage2_imgs/`. Chạy inference trên toàn bộ query; không lọc theo nhãn `Swap`/`Negation`. Có thể dùng `--scope routed` với router chỉ dựa vào ảnh tham chiếu và câu lệnh.
2. **Sắp xếp tối ưu KV-Cache:** Sắp xếp query theo `(query_image_signature, query_image_signature2, query_id)` giống `stage-2-reranker/run_stage2_pinpoint.py`.
3. **Chấm điểm vi phạm ràng buộc:** Gửi `[Ảnh gốc, Câu lệnh, Ảnh ứng viên]` kèm prompt hỏi ngược: *"Does the candidate image VIOLATE any requested modification, attribute swap, or explicit exclusion? Answer yes or no."*, lấy `P_violate = sigmoid(logit_yes - logit_no)`.
4. **Trộn điểm & Xuất file:** Cập nhật `S_new = S_stage2 - beta * P_violate` cho Top-15 (chọn `beta` trên CIRR Val có chèn hard negatives), giữ nguyên hạng `16–50`, xuất `top50.json` và `metrics_summary.json`.

#### 4. Tham số, Thời gian & CUs (Google AI Ultra)
| Cấu hình GPU | Tổng tham số | Thời gian (7,635×15) | Burn rate | Tổng CUs |
|---|---|---:|---:|---:|
| **A100-40GB** *(khả năng truy cập tùy tài khoản)* | `2.56B ≤ 4B` | ~12 phút | ~5.5–6.5 CU/hr | **`~1.1 – 1.3 CUs`** |
| **L4 (24GB VRAM)** | `2.56B ≤ 4B` | ~30–35 phút | ~2.33 CU/hr | **`~1.0 – 1.2 CUs`** |

---

### Hướng 3: Stage 1.5 — VLM Target Proxy Mở Rộng Ứng Viên

#### 1. Ý tưởng cốt lõi
H3 dùng `Qwen/Qwen3-VL-2B-Instruct` (`2.13B`) đọc ảnh tham chiếu + câu lệnh và tạo mô tả ảnh đích (*Target Proxy*). Text Encoder của `MMRet-large` tra `gallery.faiss` có sẵn để bổ sung ứng viên trước khi rerank. N cố định ở **50**; không chọn N, alpha hay prior bằng nhãn PinPoint. Các tham số cần tune được chọn trên CIRR Val, còn PinPoint chỉ dùng để chạy inference zero-shot và tính metrics hậu kiểm.

#### 2. Sơ đồ Pipeline (PlantUML)
```plantuml
@startuml
top to bottom direction
skinparam shadowing false
skinparam roundcorner 10
skinparam defaultFontName "Segoe UI"
skinparam packageStyle rectangle
skinparam nodesep 25
skinparam ranksep 28

package "1. PinPoint inference (7,635 queries)" #F8FAFC {
  [Input queries\nkhong dung nhan] as SUB
  database "gallery.faiss (322 MB)\n& stage2_images_336.tar" as RES
}

package "2. GPU L4 (24GB VRAM)" #EEF2FF {
  [Qwen3-VL-2B-Instruct (2.13B)\nSinh mo ta anh dich (~35 tokens)] as PROXY
  [MMRet-large Text Encoder (0.43B)\nEncode Target Proxy -> 768-d] as TENC
  [FAISS Search\nTop-50 Proxy] as FSEARCH
  [RRF Merge; injection depth N=50\n-> Top-50] as RRF
  [Qwen3-VL-2B-Instruct\nRerank Yes/No tren Top-50 moi] as RERANK
}

package "3. Ket qua" #ECFDF5 {
  [Xuat top50.json\nPinPoint metrics hau kiem] as OUT
}

SUB --> PROXY
PROXY --> TENC
TENC --> FSEARCH
RES --> FSEARCH
FSEARCH --> RRF
RRF --> RERANK
RES --> RERANK
RERANK --> OUT
@enduml
```

#### 3. Cách thực hiện từng bước
1. **Chuẩn bị tài nguyên:** Nạp `gallery.faiss` (`322 MB`) + `gallery_meta.json` và `stage2_images_336.tar` vào `/content/`.
2. **Sinh Target Proxy:** Chạy trên toàn bộ input PinPoint (hoặc `--scope routed`, router chỉ dùng tín hiệu có trong input); không lọc theo `query_category`. Dùng `Qwen/Qwen3-VL-2B-Instruct` (`max_tokens=45`, `temperature=0.0`) tạo mô tả ảnh đích.
3. **Tra FAISS & Trộn RRF:** Encode proxy bằng `MMRet-large` Text Encoder (`0.43B`), tra `gallery.faiss` lấy Top-50 Proxy, trộn với Top-50 nền bằng Reciprocal Rank Fusion. Injection depth **N=50 cố định theo quyết định người dùng**.
4. **Rerank & Xuất:** Dùng `Qwen3-VL-2B-Instruct` (`2.13B`) chấm Top-50 mới (tổng tham số `0.43B + 2.13B = 2.56B ≤ 4B`) rồi xuất prediction đầy đủ. PinPoint metrics chỉ để hậu kiểm, không chọn tham số.

#### 4. Tham số, Thời gian & CUs (Google AI Ultra)
| Cấu hình GPU | Tổng tham số | Thời gian ước tính | Burn rate | Tổng CUs |
|---|---|---:|---:|---:|
| **L4 (24GB VRAM)** | `2.56B ≤ 4B` | **~103 – 124 phút** | ~2.33 CU/hr | **`~4.0 – 4.8 CUs`** |

---

### Hướng 4 (Tinh Chỉnh Nhanh `0 CU`): Score Calibration & Reference-Copy Penalty

#### 1. Ý tưởng cốt lõi
Chạy hậu xử lý hoàn toàn trên CPU local dựa vào `raw_stage2_top50.parquet` có sẵn: thử dải trọng số trộn $\alpha \in [0.65, 0.85]$ (thay vì `0.50`) và phạt điểm các ứng viên có độ tương đồng quá cao với ảnh gốc (`Reference-Copy Penalty`) ở nhóm `Negation`/`Swap`.

#### 2. Sơ đồ Pipeline (PlantUML)
```plantuml
@startuml
top to bottom direction
skinparam shadowing false
skinparam roundcorner 10
skinparam defaultFontName "Segoe UI"
skinparam packageStyle rectangle
skinparam nodesep 25
skinparam ranksep 28

package "CPU Local (0 CU)" #ECFDF5 {
  database "raw_stage2_top50.parquet\n(7,635 x 50)" as RAW
  [Z-score S1 & S2\nQuet alpha in 0.65..0.85 (CIRR Val)] as CAL
  [Tinh cos(I_cand, I_query)\nPhat Reference-Copy > tau] as PEN
  [S_final = (1-a)*z(S1) + a*z(S2) - lambda*Pen] as FUSE
  [stage-2-reranker/fuse_and_export.py\n-> top50.json + metrics_summary.json] as OUT
}

RAW --> CAL
RAW --> PEN
CAL --> FUSE
PEN --> FUSE
FUSE --> OUT
@enduml
```

#### 3. Cách thực hiện từng bước
1. Đọc `stage-2-reranker/eval_results/raw_stage2_top50.parquet`.
2. Trên tập `cirr_val_mini` (có chèn hard negatives), grid-search $\alpha \in \{0.65, 0.70, 0.75, 0.80, 0.85\}$, ngưỡng $\tau \in \{0.82, 0.86, 0.90\}$ và hệ số phạt $\lambda \in \{0.0, 0.2, 0.5\}$.
3. Cập nhật hàm `fuse_scores` trong [`stage-2-reranker/fuse_and_export.py`](../stage-2-reranker/fuse_and_export.py) và chạy xuất lại `top50.json` + `metrics_summary.json`.

#### 4. Tham số, Thời gian & CUs
| Phần cứng | Tổng tham số | Thời gian | Tổng CUs |
|---|---|---:|---:|
| **CPU Local** | `2.56B ≤ 4B` | ~5 – 10 giây | **`0.00 CUs`** |

#### 5. Trạng thái theo protocol CIRR-only

Các tham số H4 và số liệu từng được chọn bằng sweep trên PinPoint đã bị loại khỏi kết quả dùng cho bài nộp. Hiện chưa có bộ tham số H4 hợp lệ vì chưa hoàn tất việc chọn **α, τ, λ trên CIRR Val**. Không dùng các kết quả cũ làm baseline hay gọi chúng là kết quả zero-shot hợp lệ.

Để hoàn tất H4, chạy grid search trên CIRR Val như mô tả ở bước 3, ghi lại tham số được chọn và nguồn dữ liệu, rồi mới áp cấu hình đó lên PinPoint zero-shot để xuất prediction và metrics.

---

## 3. Quy Định Format File Kết Quả Đầu Ra (Bắt Buộc Thống Nhất)

Mọi thí nghiệm sau khi chạy xong **phải xuất ra một thư mục riêng** (ví dụ: `experiments/exp_wemm_2b_2048d/`) với cấu trúc chuẩn sau để tương thích 100% với `evaluate.py` của PinPoint và `web-ui/`:

### 3.1. File dự đoán `top50.json` (Bắt buộc)
```json
{
  "00001": {
    "retrieved_items": [
      "afd9ded10f1efd368cd8294da0bb34ce",
      "7c82a190bc34e21a9087fedcba123456"
    ],
    "scores": [0.89124, 0.87310]
  },
  "00002": {
    "retrieved_items": ["..."],
    "scores": [0.76410]
  }
}
```
- **Khóa ngoài (`query_id`):** Chuỗi 5 chữ số `"00001"` đến `"07635"`.
- **`retrieved_items`:** Danh sách tối đa **50** mã `signature` sắp xếp giảm dần theo độ liên quan.
- **`scores`:** Danh sách số thực tương ứng (làm tròn 5 chữ số thập phân).

### 3.2. Bộ file thống kê & chẩn đoán đi kèm (Khuyên xuất luôn)
- `metrics_summary.json`: Chứa `model_id`, `splits` (`ALL`, `SINGLE`, `MULTI`), `by_category`, và object `diagnostics` (`param_audit.combined_billions <= 4.0`, `peak_vram_mb`, `avg_latency_ms_per_query`, `gpu_name`).
- `metrics_summary.csv`, `metrics_by_category.csv`, `per_query_eval.parquet`.

---

## 4. Kế Hoạch Chạy Độc Lập Trên Từng Phiên Colab & Hướng Dẫn Kết Nối Cho Antigravity

### 4.0. Tài sản hiện có & Cách tải nhanh (GitHub + Hugging Face Public Dataset)
- **Code & Kết quả trên GitHub:** Toàn bộ code (`stage-1-MMRet-large/`, `stage-2-reranker/`, `web-ui/`, `docs/`) và kết quả eval Stage 1 + Stage 2 (`top50.json` lớn nhất `23.6 MB`) đã có sẵn trong repo Git.
- **File nhị phân nặng trên Hugging Face (Public, không cần token):** Đã lưu sẵn tại [**`hdhphat2421/cs419-pinpoint`**](https://huggingface.co/datasets/hdhphat2421/cs419-pinpoint) với đúng cấu trúc thư mục:
  - `stage-1-MMRet-large/cache/gallery.faiss` (`321.1 MB`) + `gallery_meta.json` (`4.6 MB`) — cần cho **Hướng 3**.
  - `stage-2-reranker/cache/stage2_images_336.tar` (`1,076.9 MB`) — cần cho **Hướng 2 & 3**.
- **Cách dùng trên Colab:**
  - Nếu chạy **Hướng 1 (`WeMM-Embedding-2B`)** hoặc **Hướng 4 (`0 CU`)**: **Chỉ cần `git clone` repo GitHub là đủ 100%**, không cần tải từ Hugging Face.
  - Nếu chạy **Hướng 2 hoặc Hướng 3**: Sau khi `git clone`, chạy thêm lệnh sau để tự động đặt 3 file nặng vào đúng thư mục `cache/` trong vòng ~3 giây:
    ```python
    from huggingface_hub import snapshot_download
    snapshot_download("hdhphat2421/cs419-pinpoint", repo_type="dataset", local_dir="/content/CS419_cir_pinpoint")
    ```

### 4.1. Bảng điều phối các phiên Colab (Đề xuất, không ép buộc)

| Phiên | Thí nghiệm | Loại Runtime | Thời gian | CUs ước tính | Vị trí lưu trên Drive |
|---|---|---|---:|---:|---|
| **Session A** | **Hướng 1:** `WeMM-Embedding-2B` All-in Stage 1 | **A100-40GB** (hoặc L4) | ~35 phút | `~2.6 – 4.1 CUs` | `/content/drive/MyDrive/cir_pinpoint/exp_wemm_2b/` |
| **Session B** | **Hướng 2:** Hard-Neg Verification Top-15 | **A100-40GB** / **L4** | ~30–35 phút (L4, all) | `~1.0 – 1.2 CUs` | `/content/drive/MyDrive/cir_pinpoint/exp_h2_hardneg/` |
| **Session C** | **Hướng 3:** Stage 1.5 Target Proxy (N=50, all queries) | **L4** | ~103–124 phút | `~4.0 – 4.8 CUs` | `/content/drive/MyDrive/cir_pinpoint/exp_h3_proxy/` |
| **Local** | **Hướng 4:** Score Calibration + Ref Penalty | CPU máy cá nhân | ~10 giây | `0.00 CU` | `stage-2-reranker/eval_results/` |

> **Nguyên tắc tiết kiệm CUs:** Mỗi thí nghiệm chạy trên **1 phiên mới sạch**; không bật `High-RAM` khi dùng L4/A100-40GB; luôn gọi `os.sync()` và tắt phiên ngay (`colab stop` hoặc `runtime.unassign()`) khi lưu xong lên Drive.

### 4.2. Hướng dẫn kết nối Colab cho Antigravity

#### Cách 1 (Khuyên dùng): Điều khiển qua `colab` CLI
```powershell
# 1. Kiểm tra số dư CUs
colab usage

# 2. Tạo phiên GPU mới (A100 hoặc L4) & mount Google Drive
colab new -s exp_wemm --gpu A100
colab drivemount -s exp_wemm /content/drive

# 3. Upload script, chạy & lấy kết quả
colab upload -s exp_wemm "path\to\run_experiment.py" "/content/run_experiment.py"
"import subprocess, sys; subprocess.run([sys.executable, '/content/run_experiment.py'], check=True)" | colab exec -s exp_wemm --timeout 0
colab download -s exp_wemm "/content/drive/MyDrive/cir_pinpoint/exp_wemm_2b/top50.json" "./top50.json"

# 4. Tắt ngay phiên Colab để dừng tính CUs
colab stop -s exp_wemm
```

#### Cách 2 (Dự phòng): SSH Tunnel (`cloudflared`) từ giao diện Web Colab
1. Mở [`stage-2-reranker/colab_ssh_bootstrap.ipynb`](../stage-2-reranker/colab_ssh_bootstrap.ipynb) trên Colab, chọn Runtime (`A100` hoặc `L4`).
2. Chạy **Cell 1** (Mount Drive), **Cell 2** (Mở SSH qua `cloudflared`), và **Cell 3** (Watchdog tự `runtime.unassign()` khi có file `/content/UNASSIGN_NOW`).
3. Gửi lệnh `ssh -o ProxyCommand="cloudflared access ssh --hostname <HOST>" root@<HOST>` và `SSH PASS` cho Antigravity.
4. Khi xong việc, chạy `os.sync()` và `touch /content/UNASSIGN_NOW` để tự trả GPU.

---

## 5. Đề Xuất Cập Nhật Web UI Sau Khi Có Kết Quả (Không Ép Buộc)

### Cách A: Tích hợp nhanh (`0` dòng code)
1. Copy file `<ten_thi_nghiem>.json` (chuẩn `top50.json`) vào `web-ui/data/models/` (hoặc kéo-thả trực tiếp tại tab **`Mô hình & Hướng dẫn`** ở `http://127.0.0.1:8000`).
2. Web UI tự chấm toàn bộ `mAP@{1..50}`, `Recall@{1..50}`, `NegRecall@10` trong ~1.5 giây và đưa lên biểu đồ + chế độ đối chiếu song song.

### Cách B: Tích hợp nâng cao (Hiển thị đủ số tham số trên Leaderboard)
Lưu đủ `per_query_eval.parquet`, `metrics_summary.json` (có `diagnostics.param_audit.combined_billions`) và `model_meta.json` (`{"model_id": "...", "display_name": "..."}`) vào `web-ui/data/models/<slug>/`. Hàm `_format_model_info` trong [`web-ui/data_loader.py`](../web-ui/data_loader.py) sẽ tự đọc và hiển thị nhãn `2.72B ≤ 4B` trên Leaderboard.
