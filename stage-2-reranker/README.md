# Stage 2: Sub-4B Multimodal Reranker Pipeline (Colab Pro 2-Phase CU-Optimal)

Thư mục này triển khai **Stage 2 Reranker** cho hệ thống Zero-Shot Composed Image Retrieval trên benchmark **PinPoint (CVPR 2026)**, tuân thủ tuyệt đối giới hạn **$\le 4\text{B}$ tổng tham số** (`MMRet-large 0.43B + Qwen3-VL-Reranker-2B 2.13B = 2.56B <= 4.0B`) và quy tắc **Zero-Leakage** (chọn mô hình & hệ số trộn $\alpha$ độc lập trên **CIRR Public Val**).

---

## Cấu trúc file

| File | Chức năng |
|---|---|
| `config.py` | Hằng số đường dẫn Drive/NVMe, ngân sách ảnh (`336×336`, bội số `28px` của Qwen3-VL), hàm kiểm toán cứng tổng tham số `<= 4.0B`. |
| `prompt_builder.py` | Định dạng prompt tối ưu Prefix KV-Cache (`[Ảnh gốc] → [Câu lệnh] → [Ứng viên]`), tự động gắn nhãn tường minh `<img1>`/`<img2>` cho 895 câu Multi-Image và ràng buộc loại trừ Hard Negatives. |
| `pack_dataset_cpu.py` | **Pha 1 (CPU Runtime, ~0.02 CU):** Tải đa luồng `57,770` ảnh PinPoint + bộ CIRR Val nhỏ, resize chuẩn `336px` và đóng gói thành 1 file `.tar` (~1.3 GB) lên Google Drive. |
| `rerank_engine.py` | Engine chấm điểm `logit("yes") - logit("no")` hỗ trợ `vLLM` (Prefix Caching) và fallback `HuggingFace transformers` (`bfloat16` + `FlashAttention-2`/`SDPA`). |
| `calibrate_cirr_val.py` | **Pha 2A (L4 GPU, ~0.2 CU):** Đọ sức `Qwen3-VL-Reranker-2B` vs `Qwen3-VL-2B-Instruct` & tìm trọng số trộn $\alpha$ trên CIRR Val. |
| `run_stage2_pinpoint.py` | **Pha 2B (L4 GPU, ~0.8–1.1 CU):** Chạy toàn bộ `7,635 × 50 = 381,750` cặp có sắp xếp cụm ảnh gốc, checkpoint mỗi 500 queries lên Drive, xuất đồng thời bản **Pure** & **Calibrated Fusion**, và hỗ trợ `--auto-unassign`. |
| `fuse_and_export.py` | Hậu xử lý `0 CU` (không cần GPU): kết hợp điểm từ `raw_stage2_top50.parquet`, chấm toàn bộ `mAP@K / Recall@K / NegRecall@K (K=1,5,10,25,50)`, thống kê tỷ lệ cứu hộ & đối chiếu `metrics.csv`. |
| `colab_ssh_bootstrap.ipynb` | Notebook mở Colab SSH + Watchdog tự gọi `runtime.unassign()` trả GPU ngay khi xong. |

---

## Quy trình chạy 2 pha trên Colab Pro

### Pha 1 — Runtime CPU-Only (Tắt High-RAM, ~0.02 CU)
```bash
cd /content/CS419_cir_pinpoint/stage-2-reranker
pip install -q -r requirements.txt
python pack_dataset_cpu.py --workers 48
```

### Pha 2 — Runtime L4 GPU (24GB VRAM, Tắt High-RAM, ~1.0–1.4 CUs)
```bash
cd /content/CS419_cir_pinpoint/stage-2-reranker
pip install -q -r requirements.txt
# Khuyến nghị cài thêm vLLM để tăng tốc Prefix KV-Cache:
pip install -q "vllm>=0.8.5"

# 2A. Benchmark & hiệu chuẩn alpha trên CIRR Val (0% leakage PinPoint)
python calibrate_cirr_val.py --backend auto --batch-size 16

# 2B. Chạy full Top-50 (7,635 queries) & tự động ngắt GPU khi hoàn tất
python run_stage2_pinpoint.py --backend auto --batch-size 16 --auto-unassign
```
