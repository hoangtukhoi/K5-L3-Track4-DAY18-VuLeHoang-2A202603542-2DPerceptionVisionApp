# ThungNao · rác này bỏ thùng nào?

## 1. Ý tưởng

**Người dùng:** sinh viên ở căng tin, ký túc xá, không chắc món rác nào bỏ thùng nào.
**App:** chụp đống rác từ trên xuống → phát hiện từng món, xếp vào 5 loại (`nhua`, `giay`, `kim_loai`, `thuy_tinh`, `khac`) → đếm và chỉ số món bỏ thùng TÁI CHẾ / CÒN LẠI; món model không chắc được đánh dấu để kiểm tra lại.

**Tiêu chí "dùng được"** (đặt trước khi train; đo trên test ở ngưỡng app dùng, ghép box cùng lớp với IoU ≥ 0.5):
- F1 ≥ 0.6: bỏ sót hay báo nhầm đều dẫn tới bỏ sai thùng, nên cân bằng P và R.
- Sai số đếm ≤ 1 món/ảnh (tổng |đếm dự đoán − đếm thật| qua 5 loại).

**Kết quả: chưa đạt.** F1 = 0.358 trên test TACO và 0.366 trên tập ảnh web; sai số đếm khoảng 3 món/ảnh ở cả hai tập (mục 4). Bản hiện tại chỉ dùng được như gợi ý, người dùng cần kiểm tra lại.

## 2. Dữ liệu (data card)

| | |
|---|---|
| Train / val / test | TACO (Proença & Simões 2020, <http://tacodataset.org>, **CC BY 4.0**): 1500 ảnh rác ngoài trời, 4784 box, 60 lớp, nhãn gốc gán tay. Bản YOLO lấy từ output notebook Kaggle `ossamaelhakk/taco-trash-dataset-d-tection-segmentation`. |
| Test thứ hai | 23 ảnh rác từ Openverse, 18 tác giả, không trùng TACO, 58 box ([`data/own_test/`](data/own_test/)). Chỉ dùng để đo. |
| Phần tự làm | Gộp 60 lớp thành 5 loại; khôi phục nguồn (batch) để chia theo nguồn; soát nhãn TACO; tuyển chọn và gán nhãn tập test thứ hai. |
| Riêng tư | Ảnh rác dưới đất, không có mặt người hay biển số nhận diện được (ảnh có biển số đã bị loại khi tuyển chọn). |

**Gộp lớp** ([`docs/class-mapping.csv`](docs/class-mapping.csv)): chỉ vật tái chế phổ biến vào 4 loại tái chế; bao bì nhiều lớp, xốp, khăn giấy, đầu lọc thuốc lá, pin, giày, "Unlabeled litter" vào `khac`. Phân bố box ([`docs/class-distribution.csv`](docs/class-distribution.csv)):

| loại | train | val | test | ảnh web |
|---|---:|---:|---:|---:|
| nhua | 1530 | 233 | 299 | 15 |
| giay | 324 | 63 | 68 | 2 |
| kim_loai | 438 | 60 | 46 | 4 |
| thuy_tinh | 186 | 29 | 39 | 20 |
| khac | 1068 | 268 | 133 | 17 |

Lệch lớp: thuỷ tinh chỉ ~5% box train; chai nhựa (335 box) gấp 3 chai thuỷ tinh (104).

**Chia theo nguồn.** Bản YOLO tải về đã đổi tên ảnh thành `img_0…img_1499` và chia ngẫu nhiên theo ảnh, nên ảnh cùng đợt chụp có thể rơi vào cả train lẫn test. Giả thuyết `img_<i>` = ảnh thứ i trong `annotations.json` gốc được kiểm trên từng ảnh (số box và tỉ lệ khung hình): khớp **1500/1500**. Dữ liệu được chia lại theo batch TACO (mỗi batch là một đợt thu thập), chốt trước khi train; notebook báo lỗi nếu một batch nằm ở hai tập ([`docs/split-manifest.csv`](docs/split-manifest.csv)).

| tập | batch | ảnh | box |
|---|---|---:|---:|
| train | 1, 2, 4, 5, 6, 8, 9, 11, 12, 13, 15 | 1076 | 3546 |
| val | 3, 10 | 197 | 653 |
| test | 7, 14 | 227 | 585 |

**Soát nhãn TACO:** vẽ nhãn lên 6 ảnh train ngẫu nhiên ([`docs/label-check.jpg`](docs/label-check.jpg)), box khớp vật, không lệch do xoay EXIF. Xem 12 ảnh test lỗi nhiều nhất ([`docs/errors/`](docs/errors/)); phát hiện nhãn không nhất quán (lỗi 1). Chưa rà hết từng ảnh test TACO.

**Tập ảnh web:**
- *Nguồn:* Openverse (Flickr, Wikimedia), 12 truy vấn (vd. "litter plastic bottle", "beer bottles litter") → 128 ảnh → giữ 23. Loại ảnh có mặt người hoặc biển số, ảnh ghép, đống rác quá dày, đồ còn đang dùng.
- *Giấy phép:* CC BY 2.0 (15), CC BY-SA 2.0/4.0 (6), CC0 (1), Public Domain Mark (1); tác giả và link gốc trong [`data/own_test/sources.csv`](data/own_test/sources.csv).
- *Gán nhãn:* nhãn nháp bằng YOLO-World (zero-shot, độc lập với model được đo), sau đó sửa lớp, xoá box sai và thêm box thiếu trên từng ảnh. Ảnh vẽ nhãn: [`data/own_test/review/`](data/own_test/review/).
- *Sửa nhãn sau lượt đo đầu:* bổ sung 10 vật thật bị sót (đầu lọc thuốc lá, mẩu rác nhỏ ở `web_036`, `web_047`), box vẽ theo quan sát chứ không lấy từ dự đoán. Kết quả trước khi sửa: [`docs/own-test-metrics-before-relabel.txt`](docs/own-test-metrics-before-relabel.txt).

## 3. Model và train

- **Bài toán:** detection 5 lớp, vì một ảnh có nhiều món khác loại và app cần đếm.
- **Model:** YOLO26s (Ultralytics 8.4.225), fine-tune từ weights COCO (đã có chai, cốc; hợp với ~1.1k ảnh train). Dùng `s` thay vì `n` vì vật nhỏ, lẫn nền; app chụp ảnh tĩnh nên không cần realtime.
- **Cấu hình:** `imgsz=1024`, `batch=8`, 80 epoch, `patience=20`, `cos_lr`, `close_mosaic=10`, `seed=0`; augmentation mặc định + `flipud=0.5` (ảnh chụp từ trên xuống không có chiều "lên").
- **Vì sao 1024:** ảnh gốc tới ~4000 px, nhiều vật rất nhỏ (667 box đầu lọc thuốc lá, khoen lon, nắp chai). So với 640 ở mục 6.
- **Checkpoint:** `best.pt` theo val, epoch 55 (val mAP50 = 0.314).
- **Nơi train:** Kaggle, 1× Tesla T4, 61.9 phút.
- **Log:** [`docs/train-log.csv`](docs/train-log.csv), [`docs/train-results.png`](docs/train-results.png), [`docs/run-config.json`](docs/run-config.json), notebook kèm output [`src/lab18.ipynb`](src/lab18.ipynb). Trọng số: [`models/final.pt`](models/final.pt) (20 MB).

**Ngưỡng chọn trên val:** dự đoán val một lần ở conf 0.01, quét ngưỡng 0.05–0.90 ([`docs/val-threshold-sweep.csv`](docs/val-threshold-sweep.csv), [`docs/val-threshold.png`](docs/val-threshold.png)). Chọn **0.15** theo F1 cao nhất (val P = 0.375, R = 0.372, F1 = 0.374), lưu ở [`models/conf.txt`](models/conf.txt). F1 gần như phẳng (0.36–0.37) trong khoảng 0.15–0.35; giữ ngưỡng thấp để ít bỏ sót, bù bằng cảnh báo "không chắc" trong app.

## 4. Đo trung thực

Kết quả test: F1 = 0.358

Đo một lần sau khi chốt `models/final.pt`, ngưỡng 0.15, imgsz 1024. Log: [`docs/test-metrics.txt`](docs/test-metrics.txt), [`docs/test-errors.csv`](docs/test-errors.csv), [`docs/own-test-metrics.txt`](docs/own-test-metrics.txt), [`docs/own-test-errors.csv`](docs/own-test-errors.csv).

| chỉ số (ngưỡng 0.15, IoU 0.5) | Test TACO (227 ảnh, 585 box) | Ảnh web (23 ảnh, 58 box) |
|---|---|---|
| Precision | 0.307 (TP 251, FP 566) | 0.329 (TP 24, FP 49) |
| Recall | 0.429 (FN 334) | 0.414 (FN 34) |
| F1 | **0.358** | **0.366** |
| Sai số đếm (món/ảnh) | 3.01 | 3.09 |
| mAP50 / mAP50-95 | 0.272 / 0.217 | – |
| Ảnh đếm đúng hoàn toàn | – | 0/23 |

Theo lớp trên test TACO:

| loại | TP | FP | FN | P | R |
|---|---:|---:|---:|---:|---:|
| nhua | 157 | 217 | 142 | 0.420 | 0.525 |
| giay | 16 | 41 | 52 | 0.281 | 0.235 |
| kim_loai | 23 | 50 | 23 | 0.315 | 0.500 |
| thuy_tinh | 2 | 6 | 37 | 0.250 | 0.051 |
| khac | 53 | 252 | 80 | 0.174 | 0.398 |

Val F1 0.374 ≈ test F1 0.358 ≈ ảnh web F1 0.366: không có dấu hiệu khớp riêng với val hay riêng với kiểu ảnh TACO. Ảnh web trước khi bổ sung nhãn sót: F1 = 0.314 (48 box).

**Phân tích lỗi** (xanh lá: nhãn thật; đỏ: báo nhầm/sai lớp kèm confidence; vàng: bỏ sót):

| # | Ảnh | Lỗi | Nguyên nhân | Hướng sửa |
|---|---|---|---|---|
| 1 | [`taco_batch_14_img_598`](docs/errors/taco_batch_14_img_598.jpg) | Sót 26 box thuỷ tinh vỡ (26/37 lần sót thuỷ tinh của test) | Nhãn không nhất quán: từng mảnh vỡ + một box lớn bao cả vùng. Bỏ ảnh này vẫn sót 11 box thuỷ tinh | Quy ước 1 box/cụm mảnh vỡ; thêm ảnh thuỷ tinh |
| 2 | [`taco_batch_14_img_582`](docs/errors/taco_batch_14_img_582.jpg) | Chai bia thuỷ tinh bị đoán `khac` (0.87), `nhua` (0.62); sót 3 chai | Chai nhựa gấp 3 chai thuỷ tinh trong train | Thêm ảnh chai thuỷ tinh (chai bia, nước ngọt VN) |
| 3 | [`taco_batch_14_img_523`](docs/errors/taco_batch_14_img_523.jpg) | Dép đang mang bị báo `khac` (0.65); túi giấy bị nhiều box khác lớp chồng nhau | Lớp "Shoe" nằm trong `khac`; NMS chỉ lọc trùng trong cùng lớp | Bỏ "Shoe"; thử `agnostic_nms` |
| 4 | [`taco_batch_7_img_1224`](docs/errors/taco_batch_7_img_1224.jpg) | Sót 6 món nhựa nhỏ; cây tre báo `nhua` (0.77) | Chụp xa, vật nhỏ lẫn nền | Ngoài kịch bản app (chụp gần) |
| 5 | [`web_044`](docs/own-test-errors/web_044.jpg) | Chai thuỷ tinh rõ nét bị đoán `kim_loai` (0.85); cả tập ảnh web sót 15/20 thuỷ tinh | Như lỗi 2, xác nhận trên nguồn ảnh khác | Như lỗi 2 |
| 6 | [`web_104`](docs/own-test-errors/web_104.jpg) | 1 chai nhựa bị đếm thành 3 món | 2 box trùng cùng lớp (0.47, 0.30) lệch nhau nên lọt qua NMS | Hạ IoU của NMS / `agnostic_nms`, chọn trên val |
| 7 | [`web_047`](docs/own-test-errors/web_047.jpg) | Watermark "JoeGoaUk" báo `nhua` (0.31); nắp chai tách thành món riêng (0.55), tương tự `web_001` | Chữ in giống bao bì; TACO gán nắp riêng, nhãn ảnh web gán chai kèm nắp | Gộp nắp vào chai trong nhãn |
| 8 | [`web_033`](docs/own-test-errors/web_033.jpg) | Thẻ cắm chậu cây báo `giay` (0.85) + `kim_loai` (0.51); nhãn cổ chai bia báo 2 lần, thân chai bị sót → app báo 4 món thay vì 1 | Vật có chữ in bị coi là bao bì; box khác lớp không bị lọc (như lỗi 3) | Như lỗi 3 |

![Lỗi 1](docs/errors/taco_batch_14_img_598.jpg)
![Lỗi 2](docs/errors/taco_batch_14_img_582.jpg)
![Lỗi 3](docs/errors/taco_batch_14_img_523.jpg)
![Lỗi 4](docs/errors/taco_batch_7_img_1224.jpg)
![Lỗi 5](docs/own-test-errors/web_044.jpg)
![Lỗi 6](docs/own-test-errors/web_104.jpg)
![Lỗi 7](docs/own-test-errors/web_047.jpg)
![Lỗi 8](docs/own-test-errors/web_033.jpg)

**Giới hạn của phép đo:**
- Cả hai tập test đều là ảnh nước ngoài, chưa có ảnh căng tin hay rác Việt Nam → chưa đo đúng kịch bản app.
- Test TACO 227 ảnh từ 2 batch; vài ảnh nhiều box (lỗi 1) làm lệch số theo lớp. Ảnh web chỉ 58 box; giấy (2) và kim loại (4) quá ít để kết luận theo lớp.
- Nhãn test TACO lấy nguyên bản, chưa rà từng ảnh. Nhãn ảnh web được bổ sung một lần sau khi xem ảnh lỗi (giữ cả số trước khi sửa).
- Ghép theo IoU ≥ 0.5: box đúng vật nhưng lệch nhiều bị tính là 1 FP + 1 FN.
- Cột `sai_lop` trong `docs/test-errors.csv` gộp cả box trùng cùng lớp; `src/eval_own.py` đã tách thành `trung_lap` (2/49 FP trên ảnh web). P/R/F1 không bị ảnh hưởng.

## 5. App

[`src/app.py`](src/app.py): giao diện web Gradio (tải ảnh hoặc webcam) và CLI.

1. **Tiền xử lý giống lúc đo:** xoay theo EXIF, thu cạnh dài về 1280 px, dự đoán imgsz 1024, ngưỡng từ `models/conf.txt`. Bản đầu đưa thẳng ảnh 3024×4032 vào model và đếm một cái lon thành 2 món (`img_537`); sau khi đồng bộ tiền xử lý, kết quả khớp lúc đo.
2. **Đếm** theo 5 loại → "x món bỏ thùng TÁI CHẾ, y món bỏ thùng CÒN LẠI", kèm mẹo cho từng loại.
3. **Cảnh báo** món có confidence < 0.30 (ngưỡng + 0.15): "model không chắc, nhìn lại trước khi bỏ".
4. Nhắc điểm yếu đã đo: hay sót thuỷ tinh và vật rất nhỏ.

Demo: `docs/demo/` (ảnh kết quả + văn bản app in ra, chạy CLI trên CPU):
- [`taco_batch_14_img_537`](docs/demo/taco_batch_14_img_537-ket-qua.jpg): đúng, "2 × Kim loại" (lon + khoen lon).
- [`taco_batch_14_img_582`](docs/demo/taco_batch_14_img_582-ket-qua.jpg): sai (lỗi 2), "6 × Nhựa, 3 × Khác" trong khi phần lớn là chai thuỷ tinh.

![Demo](docs/demo/taco_batch_14_img_537-ket-qua.jpg)

Giao diện web đã chạy thử tại `http://127.0.0.1:7860`. [`docs/notebook-demo.png`](docs/notebook-demo.png): cùng logic chạy trong notebook.

## 6. Thử nghiệm thêm (tuỳ chọn)

Đổi một yếu tố: cỡ ảnh 640 → 1024; giữ nguyên split, seed, model gốc, số epoch; chọn theo val ([`docs/experiments.md`](docs/experiments.md)).

| bản | đổi gì | val mAP50 | val F1 @0.15 | val sai số đếm | test mAP50 | test F1 | train |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 | imgsz 640, batch 16 | 0.254 | 0.324 | 3.36 | 0.199 | 0.316 | 23 phút |
| v2 (nộp) | imgsz 1024, batch 8 | 0.314 | 0.374 | 2.91 | 0.272 | 0.358 | 62 phút |

v2 tốt hơn ở mọi chỉ số val. Recall test tăng ở lớp có vật nhỏ (kim loại 0.39 → 0.50, nhựa 0.47 → 0.53), thuỷ tinh giữ nguyên 0.05 → vấn đề của thuỷ tinh là dữ liệu, không phải độ phân giải.

Ghi chú: test được đo sau cả v1 và v2; lý do đổi (vật nhỏ) có từ trước và quyết định dựa trên val. Output gốc của v1 bị ghi đè khi chạy v2, số v1 được chép lại từ output đó trước khi ghi đè; tái tạo bằng `IMGSZ = 640`, `BATCH = 16`.

## 7. Hạn chế và bước tiếp

**Hạn chế:**
- Chưa thấy rác Việt Nam (khay cơm, hộp xốp, ly trà sữa, túi nilon); hiệu năng ở căng tin chưa đo.
- Thuỷ tinh gần như luôn sai (recall 0.05 TACO, 0.25 ảnh web); vật nhỏ hay bị sót.
- Đếm trùng khi box chồng nhau (lỗi 3, 6, 8); giày, watermark, vật có chữ in bị coi là rác.
- Cách gộp lớp chưa đối chiếu với đơn vị thu gom của trường.

**Nếu có thêm một tuần:**
1. Chụp 200–300 ảnh ở căng tin, ký túc xá theo 4–6 buổi; giữ 1–2 buổi làm test; gán nhãn và rà từng ảnh test.
2. Chuyển sang 3 nhóm theo Luật Bảo vệ môi trường 2020 (tái chế được / thực phẩm / còn lại): nhầm lẫn giữa các loại tái chế không còn là lỗi, khớp thùng thực tế.
3. Bỏ lớp "Shoe", "Unlabeled litter"; gộp nắp vào chai; thử `agnostic_nms`; chọn trên val.
4. So với baseline zero-shot (YOLO-World / Grounding DINO), chốt cả hai trên val, đo cùng test.

## 8. Cách chạy lại

**Train và đo test TACO (Kaggle)** – notebook [`src/lab18.ipynb`](src/lab18.ipynb):
1. Kaggle → *File → Import notebook* → `src/lab18.ipynb`.
2. *Add Input*: output notebook `ossamaelhakk/taco-trash-dataset-d-tection-segmentation` (thư mục `taco_yolo/`; tự tìm `data.yaml`, hoặc đặt `TACO_YOLO` ở ô 1). Bản gốc `kneroma/tacotrashdataset` cũng chạy được.
3. *Settings*: GPU T4, Internet On (cài ultralytics, tải weights và `annotations.json` gốc).
4. *Run All* (~70 phút) → tải `submit.zip`, giải nén `models/` và `docs/` vào gốc repo.

Cấu hình ở ô 0: `IMGSZ = 1024`, `BATCH = 8`, `EPOCHS = 80`, `SEED = 0`, `VAL_BATCHES = ["batch_3", "batch_10"]`, `TEST_BATCHES = ["batch_7", "batch_14"]`. Số có thể lệch nhẹ do GPU không hoàn toàn tất định.

**App và đo tập ảnh web (máy cá nhân, CPU được)** – `models/final.pt`, `models/conf.txt`, `data/own_test/` có sẵn trong repo:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python src/app.py                             # web: http://127.0.0.1:7860
python src/app.py --image duong/dan/anh.jpg   # CLI: lưu kết quả vào docs/demo/
python src/eval_own.py                        # đo tập ảnh web -> docs/own-test-metrics.txt
```

Windows: nếu đường dẫn repo dài, tạo môi trường trong `%TEMP%` theo [README](README.md#môi-trường-python-trên-windows).

```sh
python verify.py
```
