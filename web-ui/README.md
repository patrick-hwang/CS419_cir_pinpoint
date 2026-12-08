# PinPoint CIR Studio: phân tích lỗi và so sánh nhiều mô hình

Ứng dụng web (FastAPI + Tailwind + Chart.js, hỗ trợ chế độ Sáng/Tối) để xem kết quả truy xuất PinPoint, đối chiếu với ground truth và so sánh nhiều mô hình với các baseline của Pinterest.

## Chạy nhanh

Yêu cầu: Python 3.10+.

```powershell
git clone https://github.com/patrick-hwang/CS419_cir_pinpoint.git
cd CS419_cir_pinpoint\web-ui
pip install -r requirements.txt
python app.py
```

Mở trình duyệt tại **http://127.0.0.1:8000**. Tùy chọn: `--host`, `--port` và `--eval-dir`.

Lần chạy đầu cần internet cho font, Tailwind và Chart.js (tải từ CDN). Ground truth và `metrics.csv` đã có sẵn trong repo, nên dữ liệu không cần tải lại.

## Giao diện

| Tab | Nội dung |
| --- | --- |
| **Tổng quan** | Bảng xếp hạng so với baseline (ở đầu trang, ngưỡng ≤ 4B), thẻ KPI, biểu đồ mAP@K / Recall@K, bảng chi tiết theo ALL / Single / Multi, theo danh mục và theo nhóm dữ liệu |
| **Khám phá** | Lọc, tìm và xem từng truy vấn, đối chiếu ảnh kết quả với ground truth và với mô hình đối chiếu |
| **Mô hình** | Thêm kết quả mô hình mới (kéo-thả file `.json`) và xem hướng dẫn định dạng |

Chọn mô hình đang xem ở menu phía trên bên phải. Chọn mô hình đối chiếu ở tab Tổng quan.

## Mô hình có sẵn trong repo

Được nạp tự động khi khởi động:

| Mô hình | Nguồn dữ liệu |
| --- | --- |
| MMRet-Large Stage 1 | `stage-1-MMRet-large/eval_results/eval_stage1/` |
| Stage 2: Qwen3-VL-2B Pure Rerank / Fusion | `stage-2-reranker/eval_results/` |
| WeMM 2B (256, 512, 1024, 2048 chiều) | `web-ui/data/models/exp_wemm_2b_*` |
| OpenEmbed-0.8B Stage 1 (1024 chiều) | `web-ui/data/models/openembed-0_8b_stage_1_1024-d/` |
| OpenEmbed-0.8B + Qwen3-VL-Reranker-2B (Pure, 2,98B tham số) | `web-ui/data/models/openembed-0_8b_qwen3-vl_pure/` |
| OpenEmbed-0.8B + Qwen3-VL-Reranker-2B Fusion (a=0.50, 2,98B tham số) | `web-ui/data/models/openembed-0_8b_qwen3-vl_fusion_a0_50/` |

## Cấu trúc thư mục `data/`

```text
web-ui/data/
  pinpoint_licensed.parquet   # ground truth PinPoint (tự tải từ GitHub nếu thiếu)
  metrics.csv                 # baseline của Pinterest (tự tải nếu thiếu)
  models/
    <tên-mô-hình>/
      metrics_summary.json    # chỉ số tổng hợp
      per_query_eval.parquet  # điểm từng truy vấn
      model_meta.json         # model_id và display_name
```

Thư mục `web-ui/data/` được phép đưa vào Git để teammate clone về là nạp được dữ liệu và kết quả mô hình. Khi thêm mô hình mới và muốn chia sẻ, dùng:

```powershell
git add web-ui/data/models/<tên-mô-hình>
```

## Thêm kết quả từ mô hình khác

File dự đoán `.json` có dạng:

```json
{
  "00001": { "retrieved_items": ["<signature_1>", "<signature_2>"], "scores": [0.91, 0.87] },
  "00002": { "retrieved_items": ["..."] }
}
```

- `retrieved_items`: tối đa 50 ảnh ứng viên theo thứ tự xếp hạng. `scores` là tùy chọn.
- `query_id` chấp nhận `"00001"` hoặc `"query_00001"`.

Hai cách đưa vào:

1. **Trên web:** vào tab **Mô hình**, nhập tên hiển thị và kéo-thả file `.json`. Hệ thống tự chấm mAP@{1,5,10,25,50}, Recall@{1,5,10,25,50}, NegRecall@10 trong khoảng vài giây và lưu vào `data/models/`.
2. **Qua thư mục:** chép file `.json` vào `web-ui/data/models/` rồi bấm **Quét lại thư mục** (hoặc khởi động lại server).

Tab Mô hình cũng có nút tải file JSON mẫu và đoạn code Python tạo file dự đoán.

## Xử lý sự cố

- **Không thấy một mô hình trong danh sách:** kiểm tra thư mục của nó có đủ `per_query_eval.parquet` và `metrics_summary.json`, rồi bấm Quét lại thư mục.
- **Cổng 8000 bị chiếm:** chạy `python app.py --port 8080`.
- **Giao diện mất kiểu chữ hoặc biểu đồ:** máy cần truy cập được CDN (Tailwind, Chart.js, Google Fonts).

## H4 với tham số cố định

Hai mô hình H4 được nạp từ `data/models/mmret_qwen_h4_fixed_a0_50_tau0_90_lam1_00/` và `data/models/openembed_qwen_h4_fixed_a0_50_tau0_90_lam1_00/`.

Tham số gán trước khi đánh giá: alpha=0.5, tau=0.90, lambda=1.0; chưa hiệu chuẩn trên dữ liệu ngoài. Điểm = 0.5*z(stage1) + 0.5*z(Qwen logits) - max(0, cosine(candidate, reference)-0.90). Với nhiều ảnh tham chiếu, lấy trung bình vector ảnh rồi chuẩn hóa L2. Không thay tập Top-50.

| Pipeline | mAP@10 | Recall@50 | NegRecall@10 |
| --- | ---: | ---: | ---: |
| MMRet + Qwen Fusion | 14.626% | 32.178% | 11.522% |
| MMRet + Qwen H4 | 14.695% | 32.178% | 11.459% |
| OpenEmbed + Qwen Fusion | 14.317% | 32.944% | 12.614% |
| OpenEmbed + Qwen H4 | 14.444% | 32.944% | 12.559% |

Đánh giá đủ 7.635 truy vấn, 50 ứng viên mỗi truy vấn. Chưa kiểm định ý nghĩa thống kê. H4 chạy CPU trên điểm/vector đã lưu, không thêm tham số mô hình hoặc GPU CU.

Code: `experiments/scripts/run_h4_fixed.py` và `experiments/scripts/export_h4_local_cosines.py`. Lệnh chạy từ repo root:

```powershell
python experiments/scripts/run_h4_fixed.py mmret
python experiments/scripts/export_h4_local_cosines.py
python experiments/scripts/run_h4_fixed.py openembed --sims experiments/cache/openembed_full/openembed_ref_cosines.json
```

Các lệnh yêu cầu thư mục kết quả đích chưa tồn tại. Để tái chạy cần vector MMRet tại `stage-1-MMRet-large/cache/`, vector OpenEmbed (`gallery.faiss`, `gallery_ids.json`) và bản xuất logits Qwen `openembed_web_inputs.zip` tại `experiments/cache/openembed_full/`. Cache lớn không đưa vào Git. Prediction đầy đủ được lưu trong `experiments/<model_id>/top50.json`; báo cáo và parquet phục vụ UI nằm trong `web-ui/data/models/<model_id>/`.
