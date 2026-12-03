# Hướng 1 — WeMM-Embedding-2B

H1 dùng `tencent/WeMM-Embedding-2B` để mã hóa ảnh gallery và truy vấn gồm một hoặc hai ảnh tham chiếu và câu lệnh. FAISS truy xuất Top-50. Cấu hình chính dùng 2048 chiều, còn 1024, 512 và 256 chiều là các cấu hình Matryoshka để đối chiếu. Nhãn PinPoint chỉ được đọc để tính điểm sau inference.

## Kết quả PinPoint

Full run trên A100 40 GB với 109.597 ảnh gallery và 7.635 truy vấn. Checkpoint dùng **2.720.809.792 tham số**.

| Cấu hình | mAP@10 | Recall@50 |
| --- | ---: | ---: |
| 2048-d (chính) | 16,55% | 41,71% |
| 1024-d | 16,41% | 41,15% |
| 512-d | 16,07% | 40,51% |
| 256-d | 15,74% | 39,84% |

## Tái lập

Đặt `gallery_meta.json` vào `stage-1-MMRet-large/cache/` và `pinpoint_licensed.parquet` vào `web-ui/data/` theo cấu trúc dữ liệu của repo. Dùng môi trường CUDA với PyTorch, FAISS, NumPy, pandas, PyArrow, Requests, Pillow, tqdm, Hugging Face Hub, `transformers==5.2.0` và `qwen-vl-utils==0.0.14`.

```bash
python experiments/scripts/run_h1_wemm_2b.py --repo-dir . \
  --drive-dir /content/drive/MyDrive/cir_pinpoint/exp_wemm_2b \
  --revision bbd6cd4bf52cfc6716f752a2df80b2706720bd95 --batch-size 16 --pilot
```

Pilot kiểm tra 128 ảnh gallery và 48 truy vấn, gồm 24 truy vấn một ảnh và 24 truy vấn hai ảnh. Bỏ `--pilot` để chạy full với cùng revision và batch size.

Thư mục Drive của lần chạy là `MyDrive/cir_pinpoint/exp_wemm_2b_a100_20261203`. Bản xuất local nằm trong `experiments/cache/h1_wemm_a100_20261203/`. Để nạp một cấu hình vào Web UI trên máy khác, tải `top50.json` của cấu hình đó trong tab **Mô hình & Hướng dẫn** và đặt tên hiển thị tương ứng.
