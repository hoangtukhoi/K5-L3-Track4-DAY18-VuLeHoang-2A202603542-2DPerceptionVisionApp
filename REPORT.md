# ThungNao · rác này bỏ thùng nào?

## 1. Ý tưởng

**Người dùng:** sinh viên ở căng tin hoặc ký túc xá đứng trước dãy thùng phân loại rác mà không chắc món nào bỏ thùng nào.
**Cách dùng:** chụp đống rác từ trên xuống. App phát hiện từng món, xếp vào 5 loại (`nhua`, `giay`, `kim_loai`, `thuy_tinh`, `khac`), đếm theo loại rồi nói bao nhiêu món vào thùng TÁI CHẾ, bao nhiêu món vào thùng CÒN LẠI. Món model không chắc được đánh dấu để người dùng tự nhìn lại.

**Con số cho biết app dùng được** (đặt trước khi train, đo trên test ở ngưỡng app dùng, ghép box theo lớp với IoU ≥ 0.5):
- F1 ≥ 0.6 (bỏ sót hoặc báo nhầm đều khiến người dùng bỏ sai thùng, nên cân bằng P và R);
- sai số đếm ≤ 1 món mỗi ảnh (tổng |đếm dự đoán − đếm thật| qua 5 loại).

**Kết quả: chưa đạt.** F1 trên test là 0.358, sai số đếm 3.01 món/ảnh (mục 4). Bản hiện tại chỉ dùng được như gợi ý kèm kiểm tra bằng mắt, chưa đủ tin để tự động đếm.

## 2. Dữ liệu (data card)

| | |
|---|---|
| Nguồn ảnh và nhãn gốc | **TACO** – Trash Annotations in Context (Proença & Simões, 2020), <http://tacodataset.org>, giấy phép **CC BY 4.0**. 1500 ảnh rác ngoài trời (đường phố, bãi cỏ, bãi biển...), 4784 box, 60 lớp, gán tay bởi nhóm TACO. |
| Bản dùng để train | Bản TACO đã chuyển sang định dạng YOLO trong output của notebook Kaggle `ossamaelhakk/taco-trash-dataset-d-tection-segmentation` (ảnh đổi tên thành `img_0 … img_1499`). |
| Tải về | Toàn bộ ảnh và box. |
| Tự làm | (1) Gộp 60 lớp thành 5 loại thùng rác, xem [`docs/class-mapping.csv`](docs/class-mapping.csv). (2) Khôi phục nguồn (batch) của từng ảnh để chia theo nguồn. (3) Chia lại train/val/test theo batch. (4) Soát nhãn bằng mắt. |
| Ảnh tự chụp | **Chưa có.** Toàn bộ số liệu trong báo cáo này đo trên ảnh TACO. Kế hoạch bổ sung ở mục 7. |
| Riêng tư | Ảnh TACO là ảnh rác, không có khuôn mặt hay biển số nhận diện được. Có ảnh lộ bàn chân người chụp (ví dụ lỗi 3 ở mục 4). |

**Gộp lớp.** Quy tắc: chỉ vật tái chế phổ biến mới vào 4 loại tái chế; bao bì nhiều lớp (gói snack, túi giấy tráng nhựa), xốp, khăn giấy, đầu lọc thuốc lá, pin, giày, "Unlabeled litter" vào `khac`. Phân bố box ([`docs/class-distribution.csv`](docs/class-distribution.csv)):

| loại | train | val | test |
|---|---:|---:|---:|
| nhua | 1530 | 233 | 299 |
| giay | 324 | 63 | 68 |
| kim_loai | 438 | 60 | 46 |
| thuy_tinh | 186 | 29 | 39 |
| khac | 1068 | 268 | 133 |

Lệch lớp rõ: `thuy_tinh` chỉ chiếm 5% box train, trong khi chai nhựa (335 box) nhiều gấp 3 chai thuỷ tinh (104).

**Khôi phục nguồn.** Bản YOLO đã mất tên batch và tự chia ngẫu nhiên theo ảnh, có nguy cơ rò rỉ giữa các ảnh cùng đợt chụp. Mình giả thuyết `img_<i>` là ảnh thứ i trong `annotations.json` gốc của TACO, rồi kiểm từng ảnh: số box trong nhãn YOLO phải bằng số annotation gốc và tỉ lệ khung hình phải khớp. Kết quả: **khớp 1500/1500**. Batch của từng ảnh lấy theo file gốc.

**Chia theo nguồn.** Bỏ cách chia sẵn của bản YOLO. Mỗi batch TACO (một đợt thu thập) nằm trọn trong một tập, notebook dừng báo lỗi nếu một batch rơi vào hai tập. Batch val/test được chốt trước khi train ([`docs/split-manifest.csv`](docs/split-manifest.csv)):

| tập | batch | ảnh | box |
|---|---|---:|---:|
| train | 1, 2, 4, 5, 6, 8, 9, 11, 12, 13, 15 | 1076 | 3546 |
| val | 3, 10 | 197 | 653 |
| test | 7, 14 | 227 | 585 |

**Soát nhãn.** Không gán nhãn mới nên không có thời gian gán. Soát bằng cách vẽ nhãn đã chuyển đổi lên 6 ảnh train ngẫu nhiên ([`docs/label-check.jpg`](docs/label-check.jpg)): box khớp vật, không lệch do xoay EXIF. Thêm 12 ảnh test có nhiều lỗi nhất ([`docs/errors/`](docs/errors/)). **Chưa rà từng ảnh test.** Khi xem ảnh lỗi thấy nhãn TACO có chỗ không nhất quán (lỗi 1 ở mục 4).

## 3. Model và train

- **Bài toán:** object detection 5 lớp. Detection chứ không phải classification vì một ảnh thường có nhiều món khác loại và app cần đếm.
- **Mô hình:** YOLO26s (Ultralytics 8.4.225), fine-tune từ weights COCO. Weights COCO đã biết chai, cốc nên hợp với dữ liệu nhỏ (khoảng 1.1k ảnh train). Bản `s` thay vì `n` vì vật nhỏ, lẫn nền; app chụp ảnh tĩnh nên không cần tốc độ realtime.
- **Cấu hình cuối:** `imgsz=1024`, `batch=8`, 80 epoch, `patience=20`, `cos_lr`, `close_mosaic=10`, `seed=0`. Augmentation mặc định (mosaic, HSV, lật ngang) thêm `flipud=0.5` vì rác chụp từ trên xuống không có chiều "lên".
- **Lý do chọn 1024:** ảnh gốc tới khoảng 4000 px, nhiều vật rất nhỏ (667 box đầu lọc thuốc lá, khoen lon, nắp chai). So 640 với 1024 trên val ở mục 6.
- **Chọn checkpoint:** `best.pt` theo val mAP, là epoch 55 (val mAP50 = 0.314). Train loss còn giảm tới epoch 80 nhưng val mAP đi ngang từ khoảng epoch 55.
- **Nơi train:** Kaggle, 1 GPU Tesla T4, 61.9 phút.
- **Log:** [`docs/train-log.csv`](docs/train-log.csv), [`docs/train-results.png`](docs/train-results.png), cấu hình [`docs/run-config.json`](docs/run-config.json), notebook đã chạy kèm output [`src/lab18.ipynb`](src/lab18.ipynb). Trọng số: [`models/final.pt`](models/final.pt) (20 MB).

**Chọn ngưỡng trên val.** Dự đoán val một lần ở conf 0.01, rồi thử ngưỡng 0.05 → 0.90, ghép theo lớp với IoU ≥ 0.5 ([`docs/val-threshold-sweep.csv`](docs/val-threshold-sweep.csv), [`docs/val-threshold.png`](docs/val-threshold.png)). Chọn ngưỡng có F1 cao nhất: **0.15** (val P = 0.375, R = 0.372, F1 = 0.374), lưu ở [`models/conf.txt`](models/conf.txt). F1 gần như phẳng (0.36–0.37) trong khoảng 0.15–0.35; ngưỡng cao hơn giảm báo nhầm nhưng bỏ sót nhiều hơn.

## 4. Đo trung thực

Kết quả test: F1 = 0.358

Đo **một lần** sau khi chốt model (`models/final.pt`), ngưỡng 0.15 và imgsz 1024. Test gồm 227 ảnh, 585 box của batch 7 và 14, model chưa từng thấy batch nào trong đó. Log: [`docs/test-metrics.txt`](docs/test-metrics.txt), danh sách từng lỗi: [`docs/test-errors.csv`](docs/test-errors.csv).

| chỉ số (test, ngưỡng 0.15, IoU 0.5) | giá trị |
|---|---|
| Precision | 0.307 (TP 251, FP 566) |
| Recall | 0.429 (FN 334) |
| F1 | **0.358** (mục tiêu 0.6: chưa đạt) |
| Sai số đếm | **3.01 món/ảnh** (mục tiêu ≤ 1: chưa đạt) |
| mAP50 / mAP50-95 (Ultralytics) | 0.272 / 0.217 |

| loại | TP | FP | FN | P | R |
|---|---:|---:|---:|---:|---:|
| nhua | 157 | 217 | 142 | 0.420 | 0.525 |
| giay | 16 | 41 | 52 | 0.281 | 0.235 |
| kim_loai | 23 | 50 | 23 | 0.315 | 0.500 |
| thuy_tinh | 2 | 6 | 37 | 0.250 | 0.051 |
| khac | 53 | 252 | 80 | 0.174 | 0.398 |

Val (F1 0.374) và test (F1 0.358) gần nhau, không có dấu hiệu chọn cấu hình bị khớp riêng với val.

**Phân tích lỗi.** Màu trong ảnh: xanh lá là nhãn thật mà model đã tìm thấy; đỏ là báo nhầm hoặc sai lớp kèm confidence; vàng là bỏ sót.

**Lỗi 1: thuỷ tinh vỡ, nhãn không nhất quán.** [`taco_batch_14_img_598`](docs/errors/taco_batch_14_img_598.jpg): 26 lần bỏ sót `thuy_tinh` trong một ảnh. Mảnh chai vỡ được gán từng mảnh, đồng thời một box lớn bao cả vùng. Riêng ảnh này chiếm 26/37 lần bỏ sót thuỷ tinh trên test, nên recall 0.05 của `thuy_tinh` phần lớn do một ảnh. Bỏ ảnh này ra, model vẫn bỏ sót 11 box thuỷ tinh khác, nên lớp này yếu thật chứ không chỉ do một ảnh. Cách sửa: quy ước gán nhãn (một box cho một cụm mảnh vỡ), thêm ảnh thuỷ tinh.

![Lỗi 1](docs/errors/taco_batch_14_img_598.jpg)

**Lỗi 2: chai thuỷ tinh bị gọi là nhựa / khác.** [`taco_batch_14_img_582`](docs/errors/taco_batch_14_img_582.jpg): chai bia thuỷ tinh nâu bị đoán `khac` (0.87) và `nhua` (0.62), còn 3 chai thật bị bỏ sót. Trong train, chai nhựa nhiều gấp 3 chai thuỷ tinh, nên model học "hình chai → nhựa". Trong cùng ảnh, mảnh lon trắng và sợi kim loại cũng bị bỏ sót. Đây là lỗi nguy hiểm nhất cho app: thuỷ tinh bỏ sai thùng có thể làm vỡ. Cách sửa: thêm ảnh chai thuỷ tinh (đặc biệt chai bia, chai nước ngọt ở Việt Nam), cân lại lớp.

![Lỗi 2](docs/errors/taco_batch_14_img_582.jpg)

**Lỗi 3: dép đang mang bị coi là rác, box chồng nhau khác lớp.** [`taco_batch_14_img_523`](docs/errors/taco_batch_14_img_523.jpg): chiếc dép trên chân người chụp bị báo `khac` (0.65), vì lớp "Shoe" của TACO nằm trong `khac`. Trên túi giấy, model đặt nhiều box chồng nhau với lớp khác nhau (`nhua`, `khac`, `giay`): NMS mặc định chạy riêng từng lớp nên không loại được, và app sẽ đếm một món thành nhiều món. Cách sửa: bỏ "Shoe" khỏi nhãn; thử NMS không phân lớp (`agnostic_nms`), chọn trên val.

![Lỗi 3](docs/errors/taco_batch_14_img_523.jpg)

**Lỗi 4: chụp xa, vật nhỏ lẫn nền.** [`taco_batch_7_img_1224`](docs/errors/taco_batch_7_img_1224.jpg): rác trôi giữa bèo, chụp từ xa. Bỏ sót 6 món nhựa nhỏ, còn một cây tre trắng bị báo `nhua` (0.77). Cảnh này nằm ngoài kịch bản của app (chụp gần), nhưng chiếm phần lớn TACO, nên kéo số đo xuống.

![Lỗi 4](docs/errors/taco_batch_7_img_1224.jpg)

**Giới hạn của phép đo:**
- Test chỉ có ảnh TACO chụp ngoài trời ở nước ngoài, không có ảnh căng tin hay rác Việt Nam. Số trên **không** đo đúng kịch bản app.
- 227 ảnh từ 2 batch; vài ảnh nhiều box (như lỗi 1) chi phối số theo lớp, nhất là `thuy_tinh` (39 box).
- Nhãn test lấy nguyên từ TACO, chưa rà từng ảnh.
- Ghép theo IoU 0.5: box đúng vật nhưng lệch nhiều vẫn bị tính là một FP cộng một FN.

## 5. App

[`src/app.py`](src/app.py) có hai chế độ: giao diện web Gradio (tải ảnh hoặc chụp webcam) và CLI. Cách app dùng kết quả model:
1. Xử lý ảnh **giống hệt lúc đo test**: xoay theo EXIF, thu cạnh dài về 1280 px, dự đoán với imgsz 1024 ở ngưỡng đã chọn trên val (`models/conf.txt` = 0.15). Bản đầu của app đưa thẳng ảnh gốc 3024×4032 vào model; trên ảnh `img_537`, lon bị nhận thành 2 món (`kim_loai` 0.29 và `giay` 0.38 chồng nhau), trong khi lúc đo test ảnh này không có lỗi. Sau khi cho app xử lý ảnh giống notebook, kết quả khớp với lúc đo.
2. **Đếm** số món theo 5 loại, cộng thành "x món bỏ thùng TÁI CHẾ, y món bỏ thùng CÒN LẠI", kèm mẹo cho từng loại (tráng sạch chai nhựa, gói thuỷ tinh vỡ...).
3. **Cảnh báo** những món có confidence < 0.30 (ngưỡng + 0.15): "model không chắc, nhìn lại trước khi bỏ". Ngưỡng thấp (0.15) giúp ít bỏ sót, còn cảnh báo này bù cho việc báo nhầm nhiều.
4. Nhắc giới hạn đã đo: hay bỏ sót thuỷ tinh và vật rất nhỏ.

Demo: `docs/demo/`, gồm ảnh kết quả và văn bản app in ra khi chạy CLI (`python src/app.py --image ...`, CPU) trên 2 ảnh test TACO tải bản gốc từ URL trong `annotations.json`:

- [`taco_batch_14_img_537`](docs/demo/taco_batch_14_img_537-ket-qua.jpg): **đúng**. "Thấy 2 món: 2 bỏ thùng TÁI CHẾ… 2 × Kim loại" (lon và khoen lon).
- [`taco_batch_14_img_582`](docs/demo/taco_batch_14_img_582-ket-qua.jpg): **sai**, cùng ảnh với lỗi 2. App bảo "6 × Nhựa, 3 × Khác", trong khi phần lớn là chai bia thuỷ tinh. Đây là kiểu sai người dùng sẽ gặp; cảnh báo "không chắc" chỉ bắt được 2 món.

![Demo app đúng](docs/demo/taco_batch_14_img_537-ket-qua.jpg)

Giao diện web Gradio (`python src/app.py`) đã chạy thử lên được ở `http://127.0.0.1:7860`. [`docs/notebook-demo.png`](docs/notebook-demo.png) là cùng logic chạy trong notebook.

## 6. Thử nghiệm thêm (tuỳ chọn)

Đổi một thứ: **cỡ ảnh 640 → 1024**, giữ nguyên split, seed, base model và số epoch. Chọn phiên bản bằng val. Chi tiết: [`docs/experiments.md`](docs/experiments.md).

| tag | đổi gì | val mAP50 | val F1 @0.15 | val sai số đếm | test mAP50 | test F1 | train |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 | imgsz 640, batch 16 | 0.254 | 0.324 | 3.36 | 0.199 | 0.316 | 23 phút |
| **v2 (final)** | imgsz 1024, batch 8 | **0.314** | **0.374** | **2.91** | 0.272 | 0.358 | 62 phút |

Chọn v2 vì val tăng ở mọi chỉ số. Recall test tăng ở các lớp có vật nhỏ (`kim_loai` 0.39 → 0.50, `nhua` 0.47 → 0.53), không tăng ở `thuy_tinh` (0.05 → 0.05): vấn đề của thuỷ tinh là dữ liệu, không phải độ phân giải.

**Minh bạch:** test được đo cả sau v1 lẫn sau v2. Quyết định chuyển sang 1024 dựa trên lý do có trước (vật nhỏ) và được xác nhận trên val. Output gốc của v1 đã bị ghi đè khi chạy v2; số v1 được chép lại từ các file output của lượt đó trước khi bị ghi đè. Tái tạo v1 bằng cách đặt `IMGSZ = 640`, `BATCH = 16` trong notebook.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời:**
- **Lệch miền:** model học trên rác ngoài trời ở nước ngoài, chưa thấy khay cơm căng tin, hộp xốp, ly trà sữa, túi nilon Việt Nam. Hiệu năng ở căng tin chưa được đo và nhiều khả năng thấp hơn.
- Bỏ sai thùng với **thuỷ tinh** (recall 0.05) và vật nhỏ.
- **Đếm trùng** khi các box khác lớp chồng nhau (lỗi 3).
- Chân, giày người dùng trong khung hình bị coi là rác.
- Ranh giới "tái chế được" tuỳ nơi thu gom; cách gộp lớp ở đây là một lựa chọn, chưa đối chiếu với đơn vị thu gom tại trường.

**Nếu có thêm một tuần:**
1. **Tự chụp 200–300 ảnh** rác ở căng tin và ký túc xá, 4–6 buổi khác nhau. Mỗi buổi là một nguồn; giữ trọn 1–2 buổi làm test. Gán nhãn nháp bằng model hiện tại (ô cuối notebook), sửa tay toàn bộ, rà từng ảnh test. Báo số riêng cho ảnh tự chụp, vì đó mới là con số trả lời câu hỏi "app có dùng được không".
2. Chuyển sang **3 nhóm** theo cách phân loại của Luật Bảo vệ môi trường 2020 (*tái chế được*, *thực phẩm*, *còn lại*). Test hiện có 164 lỗi sai lớp; với 3 nhóm, nhầm lẫn giữa nhựa, giấy, kim loại và thuỷ tinh không còn là lỗi vì chúng cùng vào một thùng. Cách chia này cũng khớp với thùng ngoài đời. Lớp thực phẩm lấy từ ảnh tự chụp.
3. Bỏ "Shoe" và "Unlabeled litter" khỏi nhãn; thử `agnostic_nms`; chọn trên val.
4. So với baseline zero-shot (YOLO-World hoặc Grounding DINO với prompt "plastic bottle, can, paper..."), chốt cả hai trên val, đo cùng test.

## 8. Cách chạy lại

**Train và đo (Kaggle).** Notebook [`src/lab18.ipynb`](src/lab18.ipynb) chạy trọn: chuẩn bị dữ liệu → train → chọn ngưỡng trên val → đo test → ảnh lỗi → đóng gói.
1. Tạo notebook Kaggle, *File → Import notebook* → `src/lab18.ipynb`.
2. *Add Input* → output của notebook `ossamaelhakk/taco-trash-dataset-d-tection-segmentation` (thư mục `taco_yolo/`). Notebook tự tìm `data.yaml`; hoặc đặt `TACO_YOLO` ở ô 1. Bản gốc `kneroma/tacotrashdataset` (có `annotations.json`) cũng chạy được.
3. *Settings*: GPU T4, **Internet On** (cài ultralytics, tải weights và `annotations.json` gốc để khôi phục batch).
4. *Run All* (khoảng 70 phút). Tải `submit.zip` ở tab Output, giải nén `models/` và `docs/` vào gốc repo.

Cấu hình nằm ở ô 0: `IMGSZ = 1024`, `BATCH = 8`, `EPOCHS = 80`, `SEED = 0`, `VAL_BATCHES = ["batch_3", "batch_10"]`, `TEST_BATCHES = ["batch_7", "batch_14"]`. Số có thể lệch nhẹ giữa các lần chạy vì GPU không hoàn toàn tất định.

**Chạy app (máy cá nhân, CPU được).** Trọng số `models/final.pt` và ngưỡng `models/conf.txt` có sẵn trong repo.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python src/app.py                                   # web: mở http://127.0.0.1:7860
python src/app.py --image duong/dan/anh.jpg         # CLI: in hướng dẫn, lưu ảnh vào docs/demo/
```

Trên Windows nếu tên repo dài, tạo môi trường ở `%TEMP%` theo [README](README.md#môi-trường-python-trên-windows).

**Kiểm định dạng bài nộp:**

```sh
python verify.py
```
