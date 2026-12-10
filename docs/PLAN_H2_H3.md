# Kế Hoạch Chạy Hướng 3 & Hướng 2 (protocol CIRR-only)

> Tài liệu này là **runbook thực thi**, không phải bản mô tả ý tưởng lại lần nữa. Mọi con số baseline, số query, độ phủ ảnh và throughput dưới đây đã được **đo trực tiếp trên repo** (không lấy từ ước lượng trong `NEXT_DIRECTIONS.md`).
>
> Trạng thái: các tham số và kết quả H4 từng được chọn bằng PinPoint đã bị loại khỏi kết quả dùng cho bài nộp. H4 cần tune lại **α, τ, λ chỉ trên CIRR Val**; hiện chưa có H4 baseline hợp lệ. H3 dùng N=50 cố định theo quyết định người dùng; prior/alpha sẽ được chọn trên CIRR Val. H2/H3 code đã được chỉnh để bỏ scope theo nhãn PinPoint; CIRR tuning và smoke run vẫn cần hoàn thành trước khi tạo kết quả hợp lệ.

---

## 1. Hiện Trạng Repo (đã kiểm chứng)

### 1.1. Tài sản có sẵn

| Hạng mục | Đường dẫn | Trạng thái |
|---|---|---|
| Ground truth 7,635 truy vấn | `web-ui/data/pinpoint_licensed.parquet` | ✅ có (7,635 dòng, 6,740 single) |
| Stage 1 (MMRet-large + FAISS) | `stage-1-MMRet-large/` — `gallery.faiss` (109,597 × 768), `gallery_meta.json` | ✅ có |
| Stage 2 raw logits | `stage-2-reranker/eval_results/raw_stage2_top50.parquet` | ✅ có (7,635 × 50, đủ `stage1_scores`, `stage2_logits`, `stage2_probs`) |
| Ảnh 336px đóng gói | `stage-2-reranker/cache/stage2_images_336.tar` | ✅ có — **56,608 ảnh, chỉ phủ 51.65% gallery** (xem §3.2) |
| Bản pure / fusion Stage 2 | `stage-2-reranker/eval_results/stage2_pure_rerank/`, `.../stage2_calibrated_fusion/` | ✅ có |
| Hướng 4 | `experiments/run_h4_local.py`, `stage-2-reranker/fuse_and_export.py`, CIRR Val calibration | ⚠️ cần tune lại α, τ, λ trên CIRR Val; chưa có kết quả hợp lệ |
| Khung H2 / H3 | `experiments/scripts/run_h2_hardneg.py`, `run_h3_proxy.py`, `eval_utils.py` | ⚠️ compile OK, **logic sai** (×4 lỗi chặn) |
| Engine rerank dùng lại được | `stage-2-reranker/rerank_engine.py` (`MultimodalRerankerEngine`), `prompt_builder.py`, `fuse_and_export.py` | ✅ có, đã chạy thật ở Stage 2 |
| CIRR Val loader (zero-leakage) | `stage-2-reranker/calibrate_cirr_val.py::load_or_fetch_cirr_val` | ✅ có (tải từ HF `royokong/cirr_val`) |
| Hạ tầng tải ảnh | `stage-1-MMRet-large/prepare_pinpoint.py::download_signatures` (48 threads), `pack_dataset_cpu.py::resize_to_jpeg_bytes` | ✅ tái dùng được |

### 1.2. Baseline để so sánh (ALL, 7,635 query)

| Hệ thống | mAP@1 | mAP@10 | R@50 | NegR@10 ↓ | mAP@10_noNeg |
|---|---:|---:|---:|---:|---:|
| Stage 1 MMRet-large | 0.1855 | 0.1104 | 0.3218 | 0.1019 | 0.1201 |
| Stage 2 Pure (2.56B) | 0.2050 | 0.1487 | 0.3218 | 0.1133 | 0.1740 |
| Stage 2 Fusion α=0.50 | 0.2329 | 0.1463 | 0.3218 | 0.1152 | 0.1642 |

Baseline theo tập con (Stage 2 Pure — mốc so sánh của cả H2 và H3):

| Tập con | n | mAP@10 | R@50 | NegR@10 |
|---|---:|---:|---:|---:|
| MULTI (multi-image) | 895 | 0.0389 | 0.0924 | 0.1399 |
| Negation | 328 | 0.1086 | 0.2700 | 0.2305 |
| Swap | 3,398 | 0.2017 | 0.4411 | 0.1206 |

> Lưu ý: `R@50` của Stage 1 và Stage 2 **giống hệt nhau (0.3218)** — đúng bản chất, vì Stage 2 chỉ sắp xếp lại đúng 50 ứng viên Stage 1 đưa vào. Muốn tăng `R@50` **bắt buộc phải đổi pool** → chỉ H3 làm được việc này.

> H4 chỉ được thêm vào bảng baseline sau khi α, τ, λ được chọn trên CIRR Val và áp zero-shot lên PinPoint. Các kết quả H4 cũ tune trên PinPoint không dùng làm mốc nghiệm thu.

### 1.3. Throughput thực đo (dùng để tính CUs)

Từ `stage2_pure_rerank/metrics_summary.json`: **381,750 cặp / 4,747.9 s = 80.4 cặp/s** với vLLM pooling (`max_num_seqs=128`, prefix cache), tương đương **621.9 ms/query × 50 ứng viên**. Đây là con số duy nhất có thật trong repo; mọi ước lượng thời gian dưới đây suy ra từ nó (không dùng lại con số "~6–12 phút" trong `NEXT_DIRECTIONS.md` khi chưa đối chiếu).

---

## 2. Ràng Buộc Không Được Vi Phạm

1. **≤ 4.00B tham số** cho toàn pipeline neural. Cả hai hướng đều dùng `MMRet-large (427,616,513) + Qwen3-VL-2B (2,128,000,000) = 2,555,616,513` → phải đi qua `assert_within_4b_budget()` và ghi vào `diagnostics.param_audit`.
2. **Zero-shot với PinPoint**: không dùng `positive_candidates` / `negative_candidates` để chọn ngưỡng, `β`, `τ`, `λ` hay `Top-K`. Mọi siêu tham số chọn trên **CIRR Public Val** hoặc bằng ngưỡng tiên nghiệm (0.5), ghi rõ trong báo cáo.
3. **Không re-index 109,597 ảnh** (H3 giữ nguyên `gallery.faiss`).
4. **Không thêm mô hình thứ 3** (H3 dùng chính Qwen3-VL-2B-Instruct làm proxy generator *và* reranker — cùng một checkpoint).
5. Mọi kết quả xuất theo chuẩn §3 của `NEXT_DIRECTIONS.md` (`top50.json`, `metrics_summary.json|csv`, `metrics_by_category.csv`, `per_query_eval.parquet`).

---

## 3. Chặng A — Hướng 3: Stage 1.5 VLM Target Proxy (`exp_h3_proxy`)

### 3.1. Mục tiêu và phân tích tập đích (hậu kiểm)

H3 inference chạy trên toàn bộ **7,635 query**, không lọc theo nhãn. Nhóm 895 multi-image ∪ 328 Negation (1,223 query) chỉ dùng để phân tích kết quả sau khi inference; không dùng để chọn scope hay tham số. N được cố định ở **50** theo quyết định người dùng.

| Chỉ số trên tập đích | Giá trị hiện tại (Stage 2 Pure) |
|---|---|
| Query có **ít nhất 1 positive trong Top-50** | **436 / 1,223** (multi 260/895, negation 176/328) |
| Query **không có positive nào trong Top-50** | **787 / 1,223** |

→ **787 query là trần lợi ích đo được trong nhóm phân tích này**: đó là các ca không có đáp án trong Top-50 Pure. Kết quả theo nhóm chỉ được báo cáo hậu kiểm; không dùng để thay đổi N hay chọn cấu hình.

### 3.2. ⛔ Phát hiện chặn #1: 48.35% gallery không có ảnh cục bộ

Kiểm chứng trên tar:

```
tar files                     : 56,608
  = 1,237 ảnh query (mọi query image, gồm cả ảnh 1 và ảnh 2)
  + 56,533 ứng viên Top-50 Stage 1
gallery (gallery_meta.json)   : 109,597 ảnh
ảnh trong tar ⊂ gallery       : 100% (0 ảnh lạ)
độ phủ                        : 56,608 / 109,597 = 51.65%
```

Hệ quả với code hiện tại của `run_h3_proxy.py`: pool RRF gồm Top-50 Stage 1 ∪ Top-50 Proxy. Các ứng viên **chỉ proxy mang về** phần lớn **không có file ảnh** → `resolve_img()` trả `None` → dòng đó bị gán `score = -1e9` → **bị đẩy xuống cuối Top-50**. Tức là cơ chế "phá trần Recall@50" bị vô hiệu hoá đúng ở những ứng viên mới — thứ duy nhất tạo ra giá trị. Nếu chạy nguyên trạng, H3 sẽ **chỉ đo được tác hại** (proxy đẩy ứng viên Stage 1 xuống) mà **không đo được lợi ích**.

**Cách xử lý đã triển khai:**

- Sau bước proxy + FAISS search, tính tập cần tải:
  ```python
  needed  = {s for pool in rrf_pools.values() for s in pool}
  missing = sorted(s for s in needed if not (img_dir / f"{s}.jpg").exists())
  ```
- Tải `missing` bằng `prepare_pinpoint.download_signatures(missing, out_dir, max_workers=48)` rồi `resize_to_jpeg_bytes(..., max_edge=336, quality=85)` (tái dùng nguyên hàm của Stage 1/Stage 2 — không viết downloader mới).
- Ước lượng: ≤ 61,150 ứng viên proxy thô, sau dedupe ~40–48k, trừ 51.65% đã có → **~20–25k ảnh cần tải**, ~0.5–0.7 GB, 48 threads ≈ **8–12 phút CPU**.
- Ghi `experiments/exp_h3_proxy/proxy_coverage.json`: `{needed, already_present, downloaded, failed}`. **Cổng kiểm soát**: nếu `downloaded > 35,000` (CDN chậm/bất thường) → dừng, chuyển sang phương án B (§3.6).
- Ảnh tải thêm nằm ở `/content/stage2_imgs/` (NVMe), **không** ghi vào tar/Drive.

> Phương án B (nếu muốn triệt tiêu rủi ro này một lần cho mãi mãi): đóng gói **toàn bộ 109,597 ảnh** ở 336px (~2.8–3.5 GB) trong một phiên CPU-only (~45–60 phút, ≈0.05 CU), lưu Drive, dùng lại cho H3 và mọi hướng sau. Đắt hơn về dung lượng Drive, rẻ hơn về CUs và loại bỏ hoàn toàn lớp lỗi này.

### 3.3. Các thay đổi đã triển khai trong code (H3)

| Trạng thái | Vị trí | Thay đổi đã triển khai |
|---|---|---|
| Đã triển khai | `run_h3_proxy.py` | Tải ảnh gallery thiếu và resize 336 trước rerank; có `--no-download` |
| Đã triển khai | `run_h3_proxy.py` | Proxy generation theo lô; rerank qua engine super-batch; ghi audit tham số/VRAM |
| Đã triển khai | `run_h3_proxy.py` | N cố định ở 50; không sweep hay chọn tham số bằng PinPoint; hỗ trợ `--scope {all,routed}` và `--base {pure,fused_h4}` |
| Đã triển khai | `run_h3_proxy.py` | Ghi coverage và xuất `rrf_only/` để báo cáo hậu kiểm |
| Đã triển khai | `run_h3_proxy.py` | Dùng vector truy vấn `composed` và kiểm tra độ phủ ứng viên |

### 3.4. Quy trình chạy — 2 phiên L4 riêng (H3 trước, H2 sau)

> **Đã chốt:** H2 và H3 chạy ở **hai phiên riêng**, không ghép chung một phiên. Mỗi phiên tự bootstrap (~4–6 phút, ≈0,2 CU: cài deps + giải nén 1,1 GB tar), đổi lại mỗi phiên chỉ mang một thí nghiệm: hỏng phiên nào không kéo theo phiên kia, checkpoint/artefact của hai hướng không trộn nhau trên Drive, và tắt được phiên ngay khi hướng đó xong.
>
> **Không chạy song song được:** tài khoản này chỉ cho **1 phiên GPU đồng thời** (kiểm 02/12/2026: phiên L4 thứ hai trả `Allocation refused (precondition failed)`), nên phiên A và phiên B bắt buộc **tuần tự**; tổng wall ~2,5–3 giờ.

**S0 — Chuẩn bị (CPU/local, 0 CU).**
- `python experiments/scripts/preflight_h3.py --inject-cap 50 --caption-backend vllm` → bảng CU ở trên (all: 381.750 cặp, 103–124 phút, 4,0–4,8 CU; trần tải 52.989 ảnh).
- Xác nhận không còn phiên Colab nào đang chạy và ghi lại số dư CU trước khi mở phiên.

**Bootstrap chung (mỗi phiên, ≈4–6 phút):**
```bash
git clone --depth 1 <repo> /content/CS419_cir_pinpoint
cd /content/CS419_cir_pinpoint
pip install -q -r stage-1-MMRet-large/requirements.txt -r stage-2-reranker/requirements.txt
pip install -q faiss-cpu qwen-vl-utils "vllm>=0.8.5"
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("hdhphat2421/cs419-pinpoint", repo_type="dataset", local_dir="/content/CS419_cir_pinpoint")
PY
mkdir -p /content/stage2_imgs
tar -xf stage-2-reranker/cache/stage2_images_336.tar -C /content/stage2_imgs
```
(Xác nhận `stage-1-MMRet-large/cache/gallery.faiss`, `gallery_meta.json`, `stage-2-reranker/cache/stage2_images_336.tar` đã đúng chỗ, `import vllm` không lỗi — nếu rơi về HF thì 381k cặp mất nhiều giờ.)

**Phiên A — H3, `--scope all` (≈105–125 phút, 4,0–4,8 CU):**
```bash
python experiments/scripts/run_h3_proxy.py \
  --repo-dir /content/CS419_cir_pinpoint \
  --drive-dir /content/drive/MyDrive/cir_pinpoint/exp_h3_proxy \
  --scope all --base pure --backend vllm --proxy-backend vllm
```
N cố định ở **50 theo quyết định người dùng**; runner không sweep/chọn N trên PinPoint. Trình tự: 7.635 caption (vLLM) → encode `composed` = `sum(mean(ảnh tham chiếu), proxy text)` (MMRet-native, đúng `indexer.py::encode_query`) → FAISS Top-50 → RRF → tải ảnh gallery thiếu → rerank → xuất `n50/` và `n50/rrf_only/`. PinPoint metrics chỉ là hậu kiểm.

**Phiên B — H2, `--scope all` (≈30–35 phút, 1,0–1,2 CU):**
```bash
python experiments/scripts/calibrate_h2_beta.py \
  --out-dir /content/drive/MyDrive/cir_pinpoint/exp_h2_calib --backend vllm
python experiments/scripts/run_h2_hardneg.py \
  --repo-dir /content/CS419_cir_pinpoint \
  --drive-dir /content/drive/MyDrive/cir_pinpoint/exp_h2_hardneg \
  --scope all --beta auto --backend vllm
```
(`calibrate` chạy trước ~5 phút; `--beta auto` tự đọc `calibration_h2_beta.json`; nếu CIRR không tải được thì dùng `--beta 1.5` và ghi rõ "chưa hiệu chuẩn".)

**Kiểm tra & xuất (0 CU, cuối mỗi phiên):** đối chiếu `metrics_summary.json` với mốc nghiệm thu; `os.sync()`; copy `experiments/exp_*/` sang Drive rồi tắt phiên.

### 3.5. Tham số, thời gian, CUs (tính từ throughput thực đo)

Bảng dưới đây là cho **cấu hình đã chốt: `--scope all`, N=50 cố định, vLLM** (số khớp `preflight_h3.py`).

| Khối | Khối lượng | Thời gian |
|---|---|---:|
| Sinh proxy (vLLM, 0,06–0,15 s/query) | 7.635 prompt × 45 token | 8–19 phút |
| Encode `composed` + FAISS Top-50 | 7.635 vector | < 1 phút |
| RRF + dựng pool N=50 cố định | CPU | < 10 giây |
| Tải ảnh thiếu | 48 threads, trần 52.989 ảnh | 15–22 phút |
| Rerank RRF Top-50 | 7.635 × 50 = 381.750 cặp @ 80.4 cặp/s | ≈ 79 phút |
| Export `n50/` + `n50/rrf_only/` và ghi Drive | 7.635 query × N=50 cố định | 3–5 phút |
| **Tổng wall** | | **≈ 103–124 phút** |

| GPU | Tổng tham số | Wall | Burn | **CUs** |
|---|---|---:|---:|---:|
| **L4 24GB** (khả dụng duy nhất) | 2.56B ≤ 4B | 103–124 phút | 2.33 CU/h | **4.0 – 4.8** |
| A100-40GB (tài khoản không cấp được) | 2.56B ≤ 4B | — | 5.5–6.5 CU/h | — |

> Ước lượng H3 cũ `0.25–0.40 CUs` đã được thay bằng con số đầy đủ trong bảng này, gồm sinh proxy và tải ảnh thiếu. Chênh lệch tuyệt đối vẫn nhỏ so với 2,000 CU/tháng.

### 3.6. Tiêu chí nghiệm thu H3

Các metrics PinPoint trong bảng dưới đây chỉ được ghi nhận để báo cáo hậu kiểm; không dùng để thay đổi N, alpha, prior hay chọn biến thể.

| Chỉ số | Mốc phải đạt | Ghi chú |
|---|---|---|
| MULTI `mAP@10` | **> 0.0389** | mốc Stage 2 Pure |
| MULTI `Recall@50` | **> 0.0924** | đây là mục tiêu chính (pool mới) |
| Negation `Recall@50` | **> 0.2700** | |
| ALL `Recall@50` | **> 0.3218** | lần đầu phá trần sau 2 stage |
| ALL `mAP@10` | **≥ 0.1463** | không thấp hơn Stage 2 Fusion α=0.50; H4 baseline chờ CIRR-only tuning |
| SINGLE `mAP@10` | báo cáo hậu kiểm | H3 chạy trên mọi query nên nhóm SINGLE cũng có thể thay đổi |
| `param_audit.combined_billions` | `2.5556 ≤ 4.0` | |

Các chỉ số theo nhóm được ghi nhận hậu kiểm để báo cáo; không dùng chúng để thay N, chọn biến thể hay chỉnh tham số sau khi xem PinPoint metrics. Nếu ảnh thiếu không tải được, ghi rõ độ phủ và giới hạn của prediction.

---

## 4. Chặng B — Hướng 2: Hard-Negative Verification Pass (`exp_h2_hardneg`)

### 4.1. Mục tiêu và cơ hội (đo được)

Các số liệu phân nhóm Swap/Negation bên dưới là chẩn đoán trên kết quả hiện có. Chúng không quyết định scope chạy hay lựa chọn beta; inference mới chạy `all` hoặc router label-free.

Tập đích Swap ∪ Negation = **3,726 query** (khớp con số trong tài liệu). Đo trên `stage2_pure_rerank/top50.json`:

| Chỉ số | Giá trị |
|---|---:|
| Query có ≥ 1 hard negative trong Top-10 | **2,252 / 3,726** |
| Tổng lượt hard negative trong Top-10 | **4,844** |
| Query có ≥ 1 positive ở hạng 11–15 (chờ được đẩy lên) | **1,096** |
| Query có **cả hai** (neg trong Top-10 **và** positive ở 11–15) | **630** |
| Tổng lượt hard negative ở hạng 11–15 | 1,599 |

→ 2,252 query có "rác" trong Top-10 là bề mặt tác động của H2; 630 query là nhóm mà cả việc đẩy neg ra **và** kéo positive vào đều xảy ra cùng lúc. Đây là hướng duy nhất trực tiếp nhắm `NegRecall@10` — chỉ số mà H4 vừa làm **xấu đi** (0.1133 → 0.1156).

### 4.2. ⛔ Hai lỗi chặn trong `run_h2_hardneg.py`

**(a) Lệch chỉ số `p_violate` (sai thứ tự ứng viên).**
`raw_stage2_top50.parquet` lưu `retrieved_items` theo **thứ tự Stage 1** (đã kiểm chứng: 12 `stage2_probs` đầu là `[0.663, 0.653, 0.654, 0.653, 0.612, 0.520, 0.472, 0.430, 0.476, ...]` — không giảm dần). Script tính `p_violate` trên `retrieved_items[:15]` (thứ tự Stage 1) nhưng lúc áp dụng lại **sắp xếp theo `stage2_probs` rồi gán `pv_list[i]` theo vị trí mới** → xác suất vi phạm bị gắn **sai ảnh**. Kết quả sẽ là nhiễu, không phải tín hiệu.

Sửa: lưu theo signature thay vì theo vị trí.
```python
p_violate_map[qid] = {sig: p for sig, p in zip(cands, probs)}
# ...
pv = [p_violate_map.get(qid, {}).get(sig, 0.0) for sig in sigs[:top_k]]
```

**(b) Sai mô hình / sai prompt cho logit yes–no.**
Script nạp `Qwen3-VL-Reranker-2B` bằng `Qwen3VLForConditionalGeneration` và dùng `logits[:, -1, :]` trên `apply_chat_template(...)` **không có block `think` rỗng**. Checkpoint reranker là mô hình **sequence-classification/pooling** (xem `rerank_engine.py` dùng `Qwen3VLForSequenceClassification` + `classifier_from_token=["no","yes"]`, và `prompt_builder.py` chủ động chèn `` trước vị trí chấm điểm). Nạp bằng lớp generation + template thiếu block think → vị trí/token "yes"/"no" **không phải chỗ mô hình đã được huấn luyện để trả lời**, logit thu được không có ý nghĩa.

Sửa: bỏ đoạn tự viết, dùng engine đã kiểm chứng.
```python
engine = MultimodalRerankerEngine(model_id=RERANKER_PRIMARY_ID, model_mode="reranker", backend="vllm")
logits, probs = engine.score_queries_superbatch(bundles)   # 10 query × 15 ứng viên / lô
```
và đổi **cực** của câu hỏi cho khớp "yes = vi phạm": thêm tham số `instruct_override: str | None = None` vào `stage-2-reranker/prompt_builder.py::build_reranker_messages` (mặc định giữ nguyên hành vi cũ, nên Stage 2 không bị ảnh hưởng), rồi truyền:
```
VIOLATION_INSTRUCT = ("Does the <Document> VIOLATE any requested modification, attribute swap, "
                      "or explicit exclusion stated in the <Query>? Answer yes or no.")
```
→ `p_violate = probs` (vì `P(yes) = P(vi phạm)`).

### 4.3. Các việc phải sửa trong code (H2)

| Mức | Vị trí | Vấn đề | Sửa |
|---|---|---|---|
| **P0** | `run_h2_hardneg.py` (dict `p_violate_map`) | Lệch chỉ số (§4.2a) | Lưu `{sig: p}`; áp dụng theo signature |
| **P0** | `run_h2_hardneg.py` (load model + prompt) | Sai lớp mô hình + thiếu block think (§4.2b) | Dùng `MultimodalRerankerEngine(backend="vllm")` + `instruct_override` |
| **P1** | chưa tồn tại | `β` chưa được hiệu chuẩn (đang hard-code 1.5) | Thêm `experiments/scripts/calibrate_h2_beta.py` (§4.4) |
| **P1** | `run_h2_hardneg.py` (xuất file) | `avg_latency_ms_per_query` chia theo `len(target_rows)` trong khi 6,412 query còn lại không được tính; `peak_vram_mb` đo sau khi engine đóng | Tính latency theo số cặp đã chấm; đo VRAM **trước** `engine.close()` |
| **P2** | xuất file | Không lưu `p_violate` để chẩn đoán | Thêm cột `p_violate` (15 giá trị đầu) vào `per_query_eval.parquet` và `hardneg_impact.json` (`neg_moved_out_top10`, `pos_moved_into_top10`) |
| **P2** | CLI | Không có chế độ chạy thử | Thêm `--max-queries` (smoke 30 query, xuất vào `experiments/_smoke/`, không copy vào `web-ui/`) |

### 4.4. Hiệu chuẩn `β` trên CIRR Val (zero-leakage)

Mục tiêu: chọn `β` **không dùng nhãn PinPoint**. Tái dùng `calibrate_cirr_val.py::load_or_fetch_cirr_val` (150 query, 20 ứng viên, tải từ `royokong/cirr_val` + `cirr_imgs`, pack `cirr_val_mini_336.tar` nếu có).

Quy trình:
1. Với mỗi query CIRR: chấm 20 ứng viên + **chính ảnh reference** (được chèn như "hard negative tổng hợp" — nó không thực hiện chỉnh sửa nào nên **phải** bị coi là vi phạm).
2. Quét `β ∈ {0.0, 0.5, 1.0, 1.5, 2.0, 3.0}` với `S_new = z(S_stage2_logit) − β · p_violate` (z-score trong nội bộ query, đúng như `fuse_scores`).
3. Chọn `β` tối đa hoá `R@1 / MRR` trên CIRR Val, kèm ràng buộc: ảnh reference phải bị đẩy xuống dưới mọi positive.
4. Ghi `experiments/scripts/../exp_h2_hardneg/calibration_h2_beta.json` + bảng `β → R@1/R@3/R@5/MRR`.

Chi phí: 150 × 21 ≈ 3,150 cặp ≈ 40 giây + tải CIRR (~2–4 phút). Chạy **trong cùng phiên** với H2, trước bước chấm 3,726 query.

Nếu CIRR không tải được (mạng/HF): dùng `β = 1.5` (thang logit) và **ghi rõ trong báo cáo là chưa hiệu chuẩn** + bảng độ nhạy `β ∈ {1.0, 1.5, 2.0}` chạy trên cùng output để thấy độ ổn định.

### 4.5. Quy trình chạy (1 phiên L4)

```bash
# S1: bootstrap (giống §3.4 S1), S2: giải nén tar
# S3a: hiệu chuẩn beta (≈5 phút)
python experiments/scripts/calibrate_h2_beta.py --backend vllm \
  --drive-dir /content/drive/MyDrive/cir_pinpoint/exp_h2_hardneg

# S3b: chấm vi phạm + xuất (≈20 phút)
python experiments/scripts/run_h2_hardneg.py \
  --repo-dir /content/CS419_cir_pinpoint \
  --drive-dir /content/drive/MyDrive/cir_pinpoint/exp_h2_hardneg \
  --backend vllm --top-k-verify 15 --beta auto
```

Thời gian cho `--scope all`: 7,635 × 15 = **114,525 cặp** @ 80.4 cặp/s ≈ **23.7 phút** + load model/I/O và calibration (~7–11 phút) ≈ **30–35 phút** → L4 **≈ 1.0–1.2 CU**. `--scope routed` dùng router dựa trên query input; không có scope lọc theo nhãn.

### 4.6. Tiêu chí nghiệm thu H2

| Chỉ số (ALL) | Mốc | Ghi chú |
|---|---|---|
| `mAP@10` | **> 0.1487** | phải vượt Stage 2 Pure baseline; không dùng H4 PinPoint-tuned làm ngưỡng |
| `NegRecall@10` | **< 0.1133** | mục tiêu chính: phải **giảm** so với Stage 2 Pure |
| `mAP@10_noNeg` | **≥ 0.1740** | không được đánh đổi quá nhiều chất lượng |
| Swap `mAP@10` | > 0.2017 (mốc Pure) | |
| Negation `mAP@10` | > 0.1086 **và** Negation `NegRecall@10` < 0.2305 | đây là nơi `β` có tác dụng rõ nhất |
| SINGLE | báo cáo hậu kiểm | H2 chạy trên toàn bộ query nên thứ hạng có thể thay đổi |

Các chỉ số H2 theo nhóm chỉ được báo cáo hậu kiểm. Không đổi β, scope hay cấu hình dựa trên PinPoint metrics; β được chốt từ CIRR Val trước khi chạy inference.

**Mở rộng tuỳ chọn (chỉ làm nếu cả hai hướng chính đã xong):** chạy H2 **trên nền H4** sau khi đã chọn cấu hình H4 hợp lệ trên CIRR Val → `exp_h2_h4_combined`; hoặc chạy H2 trên output H3 đầy đủ. Không lọc theo nhãn PinPoint.

---

## 5. Cổng Kiểm Tra 0 CU (chạy trước khi mở phiên GPU)

| # | Kiểm tra | Cách làm | Kỳ vọng |
|---|---|---|---|
| C1 | Cú pháp toàn bộ script | `python -m py_compile experiments/scripts/*.py experiments/run_h4_local.py` | OK (đã pass hôm nay) |
| C2 | Evaluator khớp baseline | Dựng `predictions` từ `stage2_pure_rerank/top50.json` rồi gọi `eval_utils.export_pinpoint_results` vào thư mục tạm | `mAP@10 = 0.1487`, `NegR@10 = 0.1133`, `R@50 = 0.3218` — sai lệch > 1e-4 là evaluator có vấn đề, dừng lại |
| C3 | FAISS ↔ meta ↔ text | `index.ntotal == len(gallery_sigs) == 109597`, `index.d == 768` | đúng |
| C4 | Độ phủ ảnh | Đếm file trong tar; tính `missing` cho tập Stage 1 Top-50 | `56,608`, `missing = 0` |
| C5 | Ánh xạ query | `normalize_qid` cho 7,635 dòng, so với key `top50.json` | khớp 100%, không có `"nan"` |
| C6 | Smoke 30 query | Chạy H2/H3 với `--max-queries 30`, xuất `experiments/_smoke/` | file hợp lệ, `scores` cùng độ dài `retrieved_items`, không ghi vào `web-ui/` |
| C7 | Ngân sách tham số | `assert_within_4b_budget(2_128_000_000, 427_616_513)` | `2.5556B`, `within_4b_budget=True` |

Chỉ khi C1–C7 xanh mới tính CUs.

---

## 6. Lịch Phiên Đề Xuất

| Phiên | Nội dung | Runtime | Wall | CUs |
|---|---|---|---:|---:|
| **P0** (local) | Sửa 4 lỗi chặn + C1–C7 | CPU local | 1–2 giờ người | 0.00 |
| **S1** | **H2**: calibrate β + verify Top-15 | L4 24GB | ~25 phút | ~0.8–1.0 |
| **S2** | **H3**: proxy + tải ảnh thiếu + rerank (N=50) | L4 24GB | ~103–124 phút | ~4.0–4.8 |
| **S3** (tuỳ chọn) | H2+H4 combined / H2 trên H3 | L4 | ~15 phút | ~0.5 |
| **S4** (0 CU) | Ráp báo cáo + Web UI + README | local | — | 0.00 |

**Thứ tự khuyến nghị: H2 trước H3.** Lý do: H2 rẻ hơn, không phụ thuộc tài nguyên ngoài (không cần tải ảnh mới), và là phép thử end-to-end cho pipeline `engine + instruct_override + export` mà H3 cũng dùng. Nếu chỉ kịp một phiên, chạy H2.

Cả hai hướng **độc lập**; H2/H3 chạy trên đủ input queries và chỉ khác phần xử lý. Thứ tự không ảnh hưởng kết quả; chỉ ảnh hưởng thứ tự phát hiện lỗi.

---

## 7. Xuất File & Tích Hợp Web UI

Mỗi hướng xuất **một thư mục riêng** theo §3 của `NEXT_DIRECTIONS.md`:

```
experiments/exp_h2_hardneg/   top50.json | metrics_summary.json | metrics_summary.csv
                              metrics_by_category.csv | per_query_eval.parquet
                              calibration_h2_beta.json | hardneg_impact.json

experiments/exp_h3_proxy/     top50.json | metrics_summary.json | metrics_summary.csv
                              metrics_by_category.csv | per_query_eval.parquet
                              target_proxies.json | proxy_coverage.json | rrf_only/
```

Tích hợp UI (đã có sẵn cơ chế, không cần sửa `web-ui/`):
- `export_pinpoint_results(..., webui_models_dir=...)` đã tự copy `per_query_eval.parquet` + `metrics_summary.json` + `model_meta.json` vào `web-ui/data/models/<slug>/`.
- `web-ui/data_loader.py::_format_model_info` đọc `diagnostics.param_audit.combined_billions` → Leaderboard hiển thị `2.5556B ≤ 4B`. Vì vậy **bắt buộc** phần `diagnostics` phải có trong `metrics_summary.json` của cả hai hướng (H2 hiện có, H3 hiện có).
- `display_name` nên nêu rõ biến thể, ví dụ `H2: Hard-Neg Verification Top-15 (β=1.5)` và `H3: Stage 1.5 Target Proxy (N=50)`.

**Lưu ý git:** `web-ui/data/` bị `.gitignore` → phải commit `experiments/exp_h2_hardneg/` và `experiments/exp_h3_proxy/` (trừ `top50.json` nếu muốn giữ repo nhẹ; khi đó UI vẫn đọc được từ `per_query_eval.parquet`).

Cập nhật tài liệu sau khi chạy: bảng kết quả trong `README.md` (§ Stage 2) + thêm mục "Kết quả H2/H3" và đánh dấu trạng thái 4 hướng trong `NEXT_DIRECTIONS.md`.

---

## 8. Rủi Ro & Đối Sách

| Rủi ro | Khả năng | Ảnh hưởng | Đối sách |
|---|---|---|---|
| Ảnh proxy mới không tải được (404/CDN chậm) | Trung bình | H3 mất lợi ích chính | `--no-download` + `proxy_coverage.json`; phương án B (pack toàn gallery) |
| H3 rerank 2B-Instruct kém hơn Reranker-2B (0.1740 vs 0.1642 ở Stage 2) | **Cao** | H3 có thể làm `mAP@10` ALL giảm dù `R@50` tăng | Giữ Pure base; xuất `rrf_only`; báo cáo `mAP@10` vs `R@50` tách bạch thay vì gộp |
| Proxy caption lệch phân bố MMRet text encoder (text-only query hiếm gặp khi index) | Trung bình | FAISS proxy Top-50 nhiễu | Chỉ dùng `composed` = `sum(mean(ảnh gốc), proxy text)` (đúng `indexer.py::encode_query`, đúng phân bố lúc index); đo riêng đóng góp của proxy bằng nhánh `rrf_only/` |
| Reranker "quá tay" với câu vi phạm → mất positive (H2) | Trung bình | `mAP@10` giảm | `β` nhỏ (0.5–1.0) làm mặc định; bảng độ nhạy; ràng buộc chỉ tác động Top-15 |
| H2 có thể làm giảm chất lượng ở một số nhóm | Chưa biết | ALL giảm | Dùng β đã chọn trên CIRR Val, chạy theo scope label-free/all; nhóm metrics PinPoint chỉ báo cáo hậu kiểm |
| vLLM lỗi trên Colab (CUDA/driver) | Thấp–TB | Chậm hơn 3–5× | `--backend hf` (đường dự phòng đã có trong engine); tăng wall time dự kiến 3× |
| Phiên Colab reset giữa chừng | TB | Mất 10–20 phút | Checkpoint sẵn: `target_proxies.json` (H3), `p_violate_cache.json` (H2), ghi mỗi 250 query |

---

## 9. Checklist Công Việc (theo thứ tự thực thi)

**Chặng P0 — sửa code (0 CU)**
- [ ] `prompt_builder.build_reranker_messages(..., instruct_override=None)` — giữ mặc định cũ, thêm `VIOLATION_INSTRUCT` vào `config.py`
- [ ] `run_h2_hardneg.py`: `p_violate_map` → `{sig: p}`; áp dụng theo signature
- [ ] `run_h2_hardneg.py`: thay khối load model/prompt bằng `MultimodalRerankerEngine(backend="vllm", model_mode="reranker")` + `score_queries_superbatch`
- [ ] `run_h2_hardneg.py`: `--beta auto`, `--max-queries`, đo VRAM trước `close()`, xuất `p_violate` + `hardneg_impact.json`
- [ ] `experiments/scripts/calibrate_h2_beta.py` (mới): hiệu chuẩn β trên CIRR Val
- [ ] `run_h3_proxy.py`: bước tải ảnh thiếu + resize 336 (`download_signatures` + `resize_to_jpeg_bytes`) + `proxy_coverage.json` + `--no-download`
- [ ] `run_h3_proxy.py`: rerank bằng engine super-batch; batch hoá sinh proxy; cố định N=50; `--max-queries`; không sweep/chọn tham số trên PinPoint
- [ ] `run_h3_proxy.py`: `--base {pure,fused_h4}` (mặc định `pure`) + xuất `rrf_only/`
- [ ] Chạy C1–C7 (§5) và ghi lại kết quả

**Chặng S1 — H2 (phiên B, riêng)**
- [ ] Phiên L4 riêng: bootstrap + giải nén tar
- [ ] Calibrate β trên CIRR Val → `calibration_h2_beta.json`
- [ ] Chấm 114.525 cặp (7.635 × 15, `--scope all`) → `experiments/exp_h2_hardneg/` → copy Drive → `os.sync()` → tắt phiên
- [ ] Đối chiếu §4.6; lưu bảng so sánh Stage2 Pure / H4 / H2

**Chặng S2 — H3 (phiên A, riêng)**
- [ ] Phiên L4 riêng: bootstrap + giải nén tar
- [ ] Sinh 7.635 proxy → FAISS → RRF → **tải ảnh thiếu** → rerank tối đa 381.750 cặp ở N=50
- [ ] `experiments/exp_h3_proxy/n50/` và `n50/rrf_only/` → Drive → tắt phiên
- [ ] Đối chiếu §3.6; kiểm tra SINGLE không đổi

**Chặng S4 — tổng hợp (0 CU)**
- [ ] Ráp bảng so sánh 5 hệ thống (Stage 1 / Pure / Fusion / H4 / H2 / H3) cho ALL + MULTI + Negation
- [ ] Web UI: xác nhận 2 model mới xuất hiện trong Leaderboard với nhãn `2.5556B ≤ 4B`
- [ ] Cập nhật `README.md` + trạng thái trong `docs/NEXT_DIRECTIONS.md`
- [ ] Commit `experiments/exp_h2_hardneg/`, `experiments/exp_h3_proxy/`, script đã sửa, `docs/PLAN_H2_H3.md`

---

## 10. Quyết Định Cần Chốt Trước Khi Chạy (đã có mặc định)

| # | Quyết định | Mặc định đề xuất | Phương án khác |
|---|---|---|---|
| D1 | Base của H2 để đo tách bạch | Stage 2 **Pure** (`mAP@10 = 0.1487`) | H4 đã tune CIRR-only — chỉ dùng sau khi có cấu hình hợp lệ |
| D2 | Base mặc định của H3 | Stage 2 **Pure** | H4 đã tune CIRR-only — chỉ dùng sau khi có cấu hình hợp lệ |
| D3 | Xử lý khoảng trống ảnh của H3 | Tải **theo nhu cầu** (~20–25k ảnh, 0.5–0.7 GB) | Pack toàn bộ 109,597 ảnh (~3 GB, ~1 giờ CPU) |
| D4 | Reranker cho H3 | Qwen3-VL-2B-**Instruct** (2.13B) — cùng checkpoint với proxy generator | Reranker-2B (không thể: cần 2 checkpoint 2B → vượt 4B nếu cộng thêm proxy generator) |
| D5 | `β` khi CIRR không tải được | `1.5` + bảng độ nhạy, ghi rõ "chưa hiệu chuẩn" | Chỉ dùng cổng cứng `p_violate > 0.5` (không tham số) |
| D6 | Phạm vi tối thiểu nếu thiếu thời gian | **Chỉ H2** (rẻ, độc lập, nhắm đúng `NegRecall@10`) | H2 + `rrf_only` của H3 (bỏ phần rerank H3) |
| D7 | Bố trí phiên Colab | **Hai phiên riêng**: H3 = phiên A, H2 = phiên B (đã chốt) | Một phiên ghép, tiết kiệm ~0,2 CU nhưng chung rủi ro |

---

## 6. Cập Nhật Sau Khi Kiểm Tra Input CodaBench & Phiên Colab (02/12/2026)

### 6.1. Trả lời câu hỏi: input có nêu câu đó là `Swap` hay `Negation` không?

**Không.** Ba bằng chứng độc lập:

1. `references/CS419-Project-Description.pdf` mục *Task Description*: **“Input: A reference image + text query”** — không có trường nhãn nào; PinPoint được khai báo là **“Private Test (Teams MUST NOT train their models on this dataset)”**.
2. `web-ui/data/pinpoint_licensed.parquet` (bản licensed công khai) có cột `query_category` = `Swap 3,398 / Context Fit 2,520 / Composition 894 / Negation 328 / Complement 307 / Explore 188`. Đây là **annotation của bản phát hành**, không phải trường input của bài nộp.
3. Không có cột `query_type` trong parquet (kiểm tra trực tiếp: `KeyError: ['query_type'] not in index`); mọi chỗ code cũ đọc `query_type` chỉ nhận về chuỗi rỗng.

**Hệ quả:** lọc theo nhãn chỉ dùng được để *đo trên dev*; pipeline nộp bài phải chạy được khi **không biết nhãn**.

**Cách xử lý (đã cài trong code, không cần chạy lại “hết” một cách mù quáng):**

- Router chỉ dùng **tín hiệu có trong input**:
  - `is_single` ⇒ suy từ **số ảnh tham chiếu** (1 hay 2 ảnh) — chính xác 100%, không phải nhãn.
  - negation ⇒ heuristic từ khoá trên `instruction` (`without`, `remove`, `exclude`, `instead of`, …).
- Đo trên `pinpoint_licensed` (0 CU): router bắt **1,589** query = **895 multi** (đúng 100% nhóm `Composition`) + **694 single** theo từ khoá. Trong 694 đó có **195/328 câu `Negation`** (recall 59.5%) nhưng cũng kéo theo 482 `Swap`, 15 `Context Fit`, 3 `Complement`. ⇒ router từ khoá cho negation **precision thấp (28%)**: chỉ nên coi là tín hiệu phụ, multi-image mới là tín hiệu chắc.
- Vì H2/H3 **chỉ thay Top-50 của các query được chọn và giữ nguyên phần còn lại**, chạy theo router vẫn xuất **đủ 7,635 dòng** `top50.json` ⇒ artifact hợp lệ để nộp, không cần nhãn.
- **H2 không cần chạy lại:** mặc định mới là `--scope all` (7,635 câu), rồi đo cả `ALL` và subset `Swap∪Neg` **từ cùng một lần chạy** (0 CU thêm).
- **H3:** chạy `--scope all` (7.635 câu) cho kết quả đầy đủ; `--scope routed` (1,589 câu) là phương án label-free rẻ hơn. Runner không còn scope chọn theo query labels.

### 6.2. Chi phí / thời gian sau khi sửa (đo 80.4 cặp/s, L4 22 GB)

| Biến thể | Query | Cặp phải chấm | Tính toán | Wall (kèm load model + I/O) | CUs (L4 ≈ 2.33 CU/h) |
|---|---:|---:|---:|---:|---:|
| Calibrate β (CIRR Val 300 câu × 21 ứng viên × 2 lượt) | 300 | ~12,600 | ~2.6 phút | ~4–5 phút | ~0.2 |
| **H2 `--scope all`** (khuyến nghị) | 7,635 | 114,525 | ~23.7 phút | ~30 phút | **~1.2** |
| H2 `--scope routed` | 1,589 | 23,835 | ~5 phút | ~9 phút | ~0.35 |
| H3 `--scope routed` | 1,589 | 79,450 | ~16.5 phút | ~30–35 phút¹ | **~1.2–1.4** |
| H3 `--scope all` (đường inference đầy đủ) | 7,635 | 381,750 | ~79 phút | ~103–124 phút¹ | **~4.0–4.8** |

¹ gồm sinh proxy (vLLM, ~0.06–0.15 s/query) + tải ảnh gallery mới cho ứng viên proxy ở N=50 (trần tải 52.989 ảnh).

**Kết luận chi phí (sau khi chốt scope `all`):** **H3 all 4,0–4,8 CU** (103–124 phút) + **H2 all ~1,0–1,2 CU** (30–35 phút) + hai lần bootstrap ≈0,4 CU ⇒ **~5,6–6,4 CU**, wall ~2,5–3 giờ (2 phiên), trên số dư 189,35 CU. Bảng H3 cũ (6–7 CU cho `all`, `--max-proxy-inject 10`) cao hơn vì chưa áp trần tải 52.989 ảnh; N hiện được giữ cố định ở 50.

### 6.3. Phiên Colab: đã tạo thử và tắt ngay (đã kiểm chứng)

| Hạng mục | Kết quả thực đo |
|---|---|
| `colab new -s <name> --gpu L4` | **READY** trong vài giây |
| Phiên GPU thứ hai **song song** | **BỊ TỪ CHỐI**: `Allocation refused (precondition failed). This can mean too many active sessions, or a temporary usage or capacity limit` ⇒ giới hạn **1 phiên GPU đồng thời**; phải chạy H3 rồi H2 tuần tự (phiên CPU song song: chưa kiểm, và không có việc gì cần) |
| `colab new -s <name> --gpu A100` | **`Service Unavailable`** (tài khoản hiện không cấp được A100) ⇒ **L4 là lựa chọn duy nhất** |
| GPU | `NVIDIA L4`, **22.0 GB VRAM** |
| Runtime | Python **3.13.16**, `torch 2.14.1+cu130`, đĩa trống **235.6 GB** |
| **vLLM** | **CHƯA cài** (`import vllm` → absent) ⇒ **bắt buộc `pip install vllm` trước**, nếu không `backend=auto` âm thầm rơi về HF và chậm 10–20× |
| Cú pháp `exec` | `printf '%s\n' "<code>" \| colab exec -s <name> --timeout 0` hoặc `colab exec -s <name> -f script.py`. **Không** truyền code làm đối số vị trí (bản 0.8.0 báo `unexpected extra argument`) |
| Lệnh có sẵn | `upload`, `download`, `ls`, `status`, `stop`, `drivemount`, `install`, `ssh`, `url`, `usage` |
| Sau khi tắt | `[colab] Session terminated.` → `Active assignments: 0`, số dư **189.35 CU không đổi** |

> Lưu ý: `docs/NEXT_DIRECTIONS.md` §4.2 dùng `"code" | colab exec` (đúng, qua stdin) nhưng bảng lệnh ở §4.1 ghi thiếu bước `pip install vllm`; và A100 không khả dụng trên tài khoản này.

### 6.4. Tối ưu chi phí / thời gian (khuyến nghị, theo thứ tự hiệu quả)

1. **Hai phiên riêng — H3 một phiên, H2 một phiên (đã chốt).** Ghép chung tiết kiệm ~5–8 phút bootstrap (≈0,2 CU) nhưng buộc hai thí nghiệm độc lập chung số phận: một lỗi ở bước tải ảnh của H3 làm mất luôn kết quả H2 (và ngược lại), hai checkpoint (`target_proxies.json`, `p_violate_cache.json`) dễ lẫn trong một phiên. Giá phải trả: mỗi phiên giải nén lại 1,1 GB tar.
2. **`pip install vllm` + `--backend vllm`** (tường minh, không để `auto`). Đây là yếu tố bậc nhất: HF fallback làm 114k cặp mất nhiều giờ thay vì 24 phút.
3. **Ghi artefact ra `/content` (NVMe) rồi copy sang Drive một lần ở cuối.** Checkpoint `p_violate`/`target_proxies` giờ ghi vào `/content/_h2_p_violate.json`, `/content/_h3_target_proxies.json` (Drive FUSE ghi JSON tăng dần rất chậm).
4. **H3 dùng N=50 cố định** theo quyết định người dùng; không chọn N bằng nhãn PinPoint. Các tham số blend/prior còn lại phải được chọn trên CIRR Val.
5. **Gallery không lưu lại** (đúng như bạn định): `gallery.faiss` 322 MB tải từ HF vài giây, chỉ cần trong RAM/đĩa tạm của phiên; `stage2_images_336.tar` mới đáng để trên Drive/HF.
6. **Shard (cho H1, không thuộc lượt này):** ghi `.npy` vào `/content/shards/` rồi `copytree` sang Drive mỗi 5 shard — không ghi trực tiếp từng file qua FUSE.
7. `--queries-per-batch 32` cho H2/H3 (32×15 = 480 cặp/lô; 32×50 = 1,600 cặp/lô) — đủ lớn để no GPU, đủ nhỏ để không OOM 22 GB.

### 6.5. Những gì đã sửa trong code (lượt này)

| File | Sửa |
|---|---|
| `stage-2-reranker/prompt_builder.py` | thêm `instruct_override` cho `build_reranker_messages` / `build_vllm_prompt_and_images`; thêm `VIOLATION_INSTRUCT`, `VIOLATION_QUESTION`. Hành vi mặc định **không đổi** (đã test: prompt cũ giữ nguyên từng ký tự). |
| `stage-2-reranker/rerank_engine.py` | hỗ trợ `instruct_override` ở cả 4 điểm dựng prompt; `score_queries_superbatch` **dùng được cả `vllm_generate`** (1 lượt generate cho cả lô) thay vì rơi về vòng lặp từng query; gom logic đọc logprob vào `_logit_diff_from_logprobs`. |
| `experiments/scripts/colab_assets.py` *(mới)* | tải + resize 336px song song, báo cáo coverage; **không import `config`** để tránh đụng tên giữa `stage-1-MMRet-large/config.py` và `stage-2-reranker/config.py`. |
| `experiments/scripts/run_h2_hardneg.py` | `p_violate` khoá theo `(qid, signature)` thay vì chỉ số; chấm qua engine super-batch; `--beta auto` đọc file hiệu chuẩn CIRR; `--scope {all,routed}`; `--max-queries`; đo VRAM/param audit **trước** `close()`; xuất thêm `p_violate.parquet`, `per_query_impact.parquet`, `hardneg_impact.json`. |
| `experiments/scripts/run_h3_proxy.py` | sinh proxy **theo lô** (left-padding); rerank qua engine super-batch; tải ảnh thiếu theo nhu cầu + `proxy_coverage.json`; query vector = `composed` (`sum(mean(ảnh gốc), proxy text)`, đúng `encode_query`); N=50 cố định; `--proxy-backend {auto,vllm,hf}`; `--base {pure,fused_h4}`; `--scope {all,routed}`; PinPoint metrics chỉ dùng hậu kiểm; xuất thêm `rrf_only/`. |
| `experiments/scripts/calibrate_h2_beta.py` *(mới)* | quét β ∈ {0, 0.5, 1, 1.5, 2, 3} trên **CIRR Public Val** (300 câu), hard-negative tổng hợp = **bản sao ảnh tham chiếu** chèn vào pool (mô phỏng đúng lỗi “reference-copy” của PinPoint) ⇒ `calibration_h2_beta.json`. Không đọc nhãn `pinpoint_licensed`. |

### 6.6. Việc còn lại trước khi lên phiên L4

1. Chạy `calibrate_h2_beta.py` (~5 phút) để có β thật, thay cho mặc định 1.5.
2. Smoke test `--max-queries 20` cho cả H2 và H3 trên L4 (≈2 phút) để xác nhận prompt/ảnh/đường dẫn.
3. Đo precision của router negation trên CIRR (0 CU) — nếu vẫn ~28% thì H3 chỉ nên route theo multi-image.
4. Sau khi có kết quả H2/H3: so với baseline Stage 2 hợp lệ (`mAP@10 > 0.1487`, `NegRecall@10 < 0.1133`, MULTI `R@50 > 0.0924`) rồi mới quyết định có dùng cho bài nộp hay không.

---

## Phụ Lục A — Trạng thái H4

Các cấu hình H4 từng được chọn hoặc so sánh bằng nhãn PinPoint không còn là kết quả hợp lệ cho bài nộp; artifacts sweep và metrics tương ứng đã bị loại. Vì vậy tài liệu không giữ bảng điểm H4 cũ hay mốc nghiệm thu dựa trên các điểm đó.

H4 cần được chạy lại theo protocol: chọn **α, τ, λ trên CIRR Val**, ghi rõ grid và tiêu chí chọn, sau đó áp cấu hình tốt nhất lên PinPoint zero-shot. Cho đến khi có kết quả đó, dùng Stage 2 Pure làm baseline H2/H3; các dự đoán H4 cũ chỉ là inference với tham số chưa hợp thức hóa.
