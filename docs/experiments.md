# Thử nghiệm: cỡ ảnh 640 → 1024

Cùng notebook, cùng split (val: batch_3, batch_10; test: batch_7, batch_14), cùng seed 0, base `yolo26s.pt`, 80 epoch, patience 20.
Chọn phiên bản bằng val; test chỉ để báo cáo.

| tag | đổi gì | val mAP50 (best epoch) | val F1 @0.15 | val sai số đếm @0.15 | test mAP50 | test P / R / F1 @0.15 | test sai số đếm | train (T4) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| v1 | imgsz 640, batch 16 | 0.254 (ep 54) | 0.324 | 3.36 | 0.199 | 0.275 / 0.371 / 0.316 | 3.12 | 23 phút |
| v2 (final) | imgsz 1024, batch 8 | 0.314 (ep 55) | 0.374 | 2.91 | 0.272 | 0.307 / 0.429 / 0.358 | 3.01 | 62 phút |

Theo lớp trên test (recall): nhua 0.465 → 0.525, giay 0.191 → 0.235, kim_loai 0.391 → 0.500, thuy_tinh 0.051 → 0.051, khac 0.338 → 0.398.

**Lý do chọn v2:** val tăng ở mọi chỉ số; vật nhỏ (đầu lọc thuốc, khoen lon, mảnh nhựa) mất chi tiết khi thu ảnh ~4000 px về 640.

**Nguồn số liệu:**
- v2: `docs/train-log.csv`, `docs/val-threshold-sweep.csv`, `docs/test-metrics.txt`, notebook đã chạy `src/lab18.ipynb`.
- v1: file output của lượt chạy v1 đã bị ghi đè; số được chép lại từ `test-metrics.txt`, `train-log.csv` và `val-threshold-sweep.csv` của lượt đó trước khi bị ghi đè. Muốn tái tạo: chạy `src/lab18.ipynb` với `IMGSZ = 640`, `BATCH = 16` (seed 0; số có thể lệch nhẹ do GPU không hoàn toàn tất định).
