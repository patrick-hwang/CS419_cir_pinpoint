# PinPoint CIR — Visual Error Analysis & Multi-Model Comparison UI

Ứng dụng Web trực quan (FastAPI + TailwindCSS + Chart.js) hỗ trợ **2 chế độ Sáng / Tối**, giúp phân tích kết quả truy xuất đối chiếu với Ground Truth và **thêm / so sánh nhiều mô hình** ngay trên giao diện.

## Khởi chạy

```powershell
cd "D:\MAIN QUEST 04 - Information Retrieval\cir_pinpoint\web-ui"
python app.py
```

Mở trình duyệt tại: **http://127.0.0.1:8000**

## Thêm kết quả từ mô hình khác

1. **Cách 1 (Trên Web UI):** Mở tab **`Mô hình & Hướng dẫn`**, nhập tên hiển thị và kéo-thả file `.json` vào khung tải lên. Hệ thống tự động chấm `mAP@{1,5,10,25,50}`, `Recall@{1,5,10,25,50}`, `NegRecall@10` trong ~1.5 giây và lưu cache tại `web-ui/data/models/`.
2. **Cách 2 (Thư mục local):** Đặt file `<ten_mo_hinh>.json` vào `web-ui/data/models/` và bấm **`Quét lại thư mục`** trên Web UI.
