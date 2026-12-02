# ThungNao · rác này bỏ thùng nào?

## 1. Ý tưởng

Ở căng tin trường giờ có mấy thùng rác phân loại đặt cạnh nhau, nhưng mình để ý là phần lớn mọi người (kể cả mình) đứng trước thùng vẫn không chắc cái ly nhựa còn dính trà sữa hay hộp giấy tráng nhựa thì bỏ vào đâu, cuối cùng bỏ đại. ThungNao là một app nhỏ cho đúng tình huống đó: chụp đống rác từ trên xuống, app khoanh từng món, xếp vào 5 loại (nhựa, giấy, kim loại, thuỷ tinh, khác), đếm lại rồi nói bao nhiêu món bỏ thùng tái chế, bao nhiêu món bỏ thùng còn lại. Món nào model không chắc thì app nhắc người dùng nhìn lại.

Trước khi train, mình đặt ra hai con số để tự hỏi "app này có dùng được không", đo trên tập test ở đúng ngưỡng app dùng:

- F1 ≥ 0.6. Mình chọn F1 chứ không ưu tiên riêng precision hay recall vì bỏ sót một món hay báo nhầm một món thì người dùng đều bỏ sai thùng như nhau.
- Sai số đếm ≤ 1 món mỗi ảnh, tức là cộng chênh lệch giữa số món app đếm và số món thật qua cả 5 loại.

Nói luôn kết quả: chưa đạt. F1 trên test là 0.358 và app đếm lệch trung bình 3 món mỗi ảnh (chi tiết ở mục 4). Với bản hiện tại, app chỉ nên dùng như một gợi ý, người dùng vẫn phải nhìn lại.

## 2. Dữ liệu (data card)

**Nguồn.** Mình dùng TACO (Trash Annotations in Context, Proença & Simões 2020, <http://tacodataset.org>), giấy phép CC BY 4.0. TACO có 1500 ảnh rác chụp ngoài trời (vỉa hè, bãi cỏ, bãi biển...), 4784 box, 60 lớp, do nhóm tác giả gán tay. Bản mình tải về là bản đã chuyển sang định dạng YOLO nằm trong output của notebook Kaggle `ossamaelhakk/taco-trash-dataset-d-tection-segmentation`. Ảnh và box đều là tải về, mình không tự gán nhãn ảnh nào.

**Phần mình tự làm** gồm ba việc: gộp lớp, khôi phục nguồn ảnh để chia dữ liệu cho đúng, và soát nhãn.

Mình chưa có ảnh tự chụp. Toàn bộ số liệu trong báo cáo đều đo trên ảnh TACO. Đây là điểm yếu lớn nhất của bài, mình viết kế hoạch bù ở mục 7.

Về riêng tư: ảnh TACO chủ yếu là rác dưới đất, không thấy khuôn mặt hay biển số. Có vài ảnh lọt chân người chụp (như lỗi 3 ở mục 4).

**Gộp 60 lớp thành 5 loại.** 60 lớp của TACO quá chi tiết so với việc người dùng chỉ cần biết bỏ thùng nào, nên mình gộp lại theo vật liệu. Nguyên tắc của mình là chỉ những thứ tái chế phổ biến mới vào 4 loại tái chế; còn bao bì nhiều lớp (gói snack, túi giấy tráng nhựa), xốp, khăn giấy, đầu lọc thuốc lá, pin, giày và lớp "Unlabeled litter" thì vào `khac`. Bảng ánh xạ đầy đủ ở [`docs/class-mapping.csv`](docs/class-mapping.csv). Sau khi gộp, số box mỗi loại ([`docs/class-distribution.csv`](docs/class-distribution.csv)):

| loại | train | val | test |
|---|---:|---:|---:|
| nhua | 1530 | 233 | 299 |
| giay | 324 | 63 | 68 |
| kim_loai | 438 | 60 | 46 |
| thuy_tinh | 186 | 29 | 39 |
| khac | 1068 | 268 | 133 |

Nhìn bảng là thấy lệch: thuỷ tinh chỉ chiếm khoảng 5% số box train, và riêng chai nhựa (335 box) đã nhiều gấp ba chai thuỷ tinh (104 box). Chuyện này quay lại ở phần phân tích lỗi.

**Khôi phục nguồn để chia dữ liệu.** Bản YOLO tải về đã đổi tên ảnh thành `img_0 … img_1499` và tự chia train/val/test ngẫu nhiên theo từng ảnh. Như vậy ảnh chụp cùng một đợt, cùng một chỗ có thể vừa nằm trong train vừa nằm trong test, và kết quả test sẽ đẹp hơn thực tế. TACO gốc thì chia ảnh theo `batch_1` đến `batch_15`, mỗi batch là một đợt thu thập, nên mình muốn chia theo batch. Mình đoán `img_<i>` chính là ảnh thứ i trong file `annotations.json` gốc của TACO, rồi kiểm lại từng ảnh: số box trong nhãn YOLO phải bằng số box gốc và tỉ lệ khung hình phải khớp. Cả 1500/1500 ảnh đều khớp, nên mình lấy batch của từng ảnh theo file gốc.

Sau đó mình bỏ cách chia sẵn và chia lại theo batch. Batch val và test được chốt trước khi train; notebook sẽ dừng báo lỗi nếu một batch nằm ở hai tập ([`docs/split-manifest.csv`](docs/split-manifest.csv)):

| tập | batch | ảnh | box |
|---|---|---:|---:|
| train | 1, 2, 4, 5, 6, 8, 9, 11, 12, 13, 15 | 1076 | 3546 |
| val | 3, 10 | 197 | 653 |
| test | 7, 14 | 227 | 585 |

**Soát nhãn.** Vì không tự gán nên mình không có thời gian gán để ghi. Mình soát bằng cách vẽ nhãn sau khi chuyển đổi lên 6 ảnh train ngẫu nhiên ([`docs/label-check.jpg`](docs/label-check.jpg)) để chắc box nằm đúng vật và không bị lệch do ảnh xoay theo EXIF. Ngoài ra mình xem kỹ 12 ảnh test sai nhiều nhất ([`docs/errors/`](docs/errors/)). Mình chưa rà hết từng ảnh test. Trong lúc xem ảnh lỗi, mình thấy nhãn TACO có chỗ không nhất quán (lỗi 1 ở mục 4).

## 3. Model và train

Mình chọn detection chứ không phải classification, vì một ảnh rác thường có nhiều món khác loại và app cần đếm từng món.

Model là YOLO26s của Ultralytics (bản 8.4.225), fine-tune từ weights đã train trên COCO. COCO đã có chai, cốc, nên bắt đầu từ đó hợp lý hơn train từ đầu khi chỉ có khoảng 1.1 nghìn ảnh train. Mình dùng bản `s` thay vì `n` vì rác thường nhỏ và lẫn vào nền; app chỉ xử lý ảnh chụp tĩnh nên không cần tốc độ realtime.

Cấu hình cuối cùng:
- `imgsz=1024`, `batch=8`, tối đa 80 epoch, dừng sớm nếu 20 epoch không cải thiện, `cos_lr`, `close_mosaic=10`, `seed=0`.
- Augmentation giữ mặc định (mosaic, đổi màu HSV, lật ngang), thêm lật dọc (`flipud=0.5`) vì ảnh rác chụp từ trên xuống thì không có chiều nào là "lên".

Lý do chọn ảnh 1024: ảnh gốc TACO to tới khoảng 4000 px, mà rất nhiều vật lại bé (riêng đầu lọc thuốc lá đã có 667 box, chưa kể khoen lon, nắp chai). Lần đầu mình train ở 640 thì kết quả kém hơn; phần so sánh ở mục 6.

Ultralytics tự giữ checkpoint tốt nhất theo val. Ở lượt cuối, đó là epoch 55 với val mAP50 = 0.314. Train loss vẫn giảm tới epoch 80, nhưng val mAP gần như đi ngang từ khoảng epoch 55.

Mình train trên Kaggle với 1 GPU Tesla T4, mất 61.9 phút. Log ở [`docs/train-log.csv`](docs/train-log.csv) và [`docs/train-results.png`](docs/train-results.png), cấu hình ở [`docs/run-config.json`](docs/run-config.json). Notebook đã chạy (còn nguyên output) là [`src/lab18.ipynb`](src/lab18.ipynb). Trọng số là [`models/final.pt`](models/final.pt) (20 MB).

**Chọn ngưỡng confidence trên val.** Mình cho model dự đoán toàn bộ ảnh val một lần ở confidence rất thấp, rồi thử lần lượt các ngưỡng từ 0.05 đến 0.90. Ở mỗi ngưỡng, một dự đoán được tính là đúng nếu cùng lớp và có IoU ≥ 0.5 với nhãn thật ([`docs/val-threshold-sweep.csv`](docs/val-threshold-sweep.csv), [`docs/val-threshold.png`](docs/val-threshold.png)). Ngưỡng cho F1 cao nhất là 0.15 (val P = 0.375, R = 0.372, F1 = 0.374), mình lưu vào [`models/conf.txt`](models/conf.txt). Thật ra F1 gần như không đổi (0.36–0.37) trong khoảng ngưỡng 0.15–0.35. Tăng ngưỡng thì bớt báo nhầm nhưng lại bỏ sót nhiều hơn, nên mình giữ ngưỡng thấp và để app cảnh báo những món không chắc.

## 4. Đo trung thực

Kết quả test: F1 = 0.358

Mình chỉ chạy đo test sau khi đã chốt model (`models/final.pt`), ngưỡng 0.15 và cỡ ảnh 1024. Tập test có 227 ảnh và 585 box, thuộc batch 7 và 14; model chưa thấy ảnh nào của hai batch này. Log ở [`docs/test-metrics.txt`](docs/test-metrics.txt), còn danh sách từng lỗi ở [`docs/test-errors.csv`](docs/test-errors.csv).

| chỉ số trên test (ngưỡng 0.15, IoU 0.5) | giá trị |
|---|---|
| Precision | 0.307 (TP 251, FP 566) |
| Recall | 0.429 (FN 334) |
| F1 | 0.358 (mục tiêu 0.6, chưa đạt) |
| Sai số đếm | 3.01 món/ảnh (mục tiêu ≤ 1, chưa đạt) |
| mAP50 / mAP50-95 (Ultralytics) | 0.272 / 0.217 |

| loại | TP | FP | FN | P | R |
|---|---:|---:|---:|---:|---:|
| nhua | 157 | 217 | 142 | 0.420 | 0.525 |
| giay | 16 | 41 | 52 | 0.281 | 0.235 |
| kim_loai | 23 | 50 | 23 | 0.315 | 0.500 |
| thuy_tinh | 2 | 6 | 37 | 0.250 | 0.051 |
| khac | 53 | 252 | 80 | 0.174 | 0.398 |

F1 trên val (0.374) và trên test (0.358) khá gần nhau, nên mình nghĩ việc chọn cấu hình trên val không bị "khớp riêng" với val.

Dưới đây là bốn lỗi mình thấy đáng nói nhất. Cách đọc ảnh: khung xanh lá là món model tìm đúng, khung đỏ là báo nhầm hoặc nhầm loại (có ghi confidence), khung vàng là món model bỏ sót.

**Lỗi 1: thuỷ tinh vỡ, và nhãn không nhất quán.** Ở ảnh [`taco_batch_14_img_598`](docs/errors/taco_batch_14_img_598.jpg), model bỏ sót 26 box thuỷ tinh. Nhìn kỹ thì đống mảnh chai vỡ được gán nhãn từng mảnh một, lại thêm một box lớn bao cả vùng. Chỉ riêng ảnh này đã chiếm 26/37 lần bỏ sót thuỷ tinh trên test, nên con số recall 0.05 của thuỷ tinh bị một ảnh kéo xuống rất nhiều. Tuy vậy, bỏ ảnh này ra thì model vẫn sót 11 box thuỷ tinh khác, nghĩa là lớp này yếu thật. Nếu tự gán nhãn, mình sẽ quy ước một box cho cả cụm mảnh vỡ, và chắc chắn phải có thêm ảnh thuỷ tinh.

![Lỗi 1](docs/errors/taco_batch_14_img_598.jpg)

**Lỗi 2: chai thuỷ tinh bị nhận là nhựa hoặc "khác".** Ở ảnh [`taco_batch_14_img_582`](docs/errors/taco_batch_14_img_582.jpg), mấy chai bia thuỷ tinh màu nâu bị đoán là `khac` (0.87) và `nhua` (0.62), còn 3 chai thì bị bỏ sót hẳn. Mình đoán nguyên nhân là trong tập train, chai nhựa nhiều gấp ba chai thuỷ tinh, nên model học kiểu "thấy hình cái chai thì là nhựa". Cũng trong ảnh này, một mảnh lon màu trắng và một sợi kim loại bị bỏ sót. Với app, đây là lỗi mình lo nhất, vì thuỷ tinh bỏ nhầm thùng thì dễ vỡ, nguy hiểm cho người thu gom. Cách sửa hợp lý nhất là thêm ảnh chai thuỷ tinh, nhất là chai bia, chai nước ngọt hay gặp ở Việt Nam.

![Lỗi 2](docs/errors/taco_batch_14_img_582.jpg)

**Lỗi 3: dép đang mang bị coi là rác, và một món bị đếm thành nhiều món.** Ở ảnh [`taco_batch_14_img_523`](docs/errors/taco_batch_14_img_523.jpg), chiếc dép trên chân người chụp bị báo là `khac` (0.65). Chuyện này cũng dễ hiểu, vì TACO có lớp "Shoe" và mình đã xếp nó vào `khac`. Lỗi thứ hai trong ảnh này đáng chú ý hơn: trên cái túi giấy, model đặt nhiều box chồng lên nhau nhưng mỗi box một loại (nhựa, khác, giấy). Bước lọc box trùng (NMS) mặc định chỉ lọc trong cùng một lớp nên không loại được những box này, và app sẽ đếm một món thành mấy món. Hướng sửa: bỏ lớp "Shoe" khỏi nhãn, và thử NMS không phân lớp (`agnostic_nms`), có so trên val.

![Lỗi 3](docs/errors/taco_batch_14_img_523.jpg)

**Lỗi 4: chụp từ xa, vật nhỏ lẫn vào nền.** Ảnh [`taco_batch_7_img_1224`](docs/errors/taco_batch_7_img_1224.jpg) chụp rác trôi giữa đám bèo từ khá xa. Model bỏ sót 6 món nhựa nhỏ, lại báo một cây tre trắng là nhựa (0.77). Kiểu ảnh này không giống cách người dùng app sẽ chụp (chụp gần đống rác của mình), nhưng TACO có rất nhiều ảnh như vậy nên chúng kéo số đo xuống.

![Lỗi 4](docs/errors/taco_batch_7_img_1224.jpg)

**Phép đo này có mấy giới hạn mình muốn nói rõ:**
- Tập test chỉ có ảnh TACO chụp ngoài trời ở nước ngoài, không có ảnh căng tin hay rác ở Việt Nam. Nên con số trên chưa trả lời được câu hỏi app có chạy tốt ở căng tin hay không.
- Test chỉ có 227 ảnh từ 2 batch. Vài ảnh nhiều box (như lỗi 1) đủ sức làm lệch số của cả một lớp, nhất là thuỷ tinh vốn chỉ có 39 box.
- Nhãn test lấy nguyên từ TACO, mình chưa rà lại từng ảnh.
- Mình ghép dự đoán với nhãn theo IoU ≥ 0.5. Một box đúng vật nhưng lệch nhiều vẫn bị tính thành một lần báo nhầm cộng một lần bỏ sót.

## 5. App

App nằm ở [`src/app.py`](src/app.py), chạy được theo hai cách: giao diện web bằng Gradio (tải ảnh lên hoặc chụp bằng webcam) và dòng lệnh. App dùng kết quả model như sau:

1. Xử lý ảnh giống hệt lúc đo test: xoay theo EXIF, thu cạnh dài về 1280 px, rồi dự đoán ở cỡ 1024 với ngưỡng 0.15 đọc từ `models/conf.txt`. Bước này mình suýt làm sai. Bản đầu tiên của app đưa thẳng ảnh gốc 3024×4032 vào model, và trên ảnh `img_537` nó nhận cái lon thành hai món (`kim_loai` 0.29 và `giay` 0.38 chồng lên nhau), trong khi lúc đo test ảnh này hoàn toàn đúng. Sửa cho app xử lý ảnh giống notebook thì kết quả khớp lại.
2. Đếm số món theo từng loại rồi gộp thành câu "x món bỏ thùng TÁI CHẾ, y món bỏ thùng CÒN LẠI", kèm một mẹo nhỏ cho từng loại (chai nhựa thì tráng sạch, bóp dẹt; thuỷ tinh vỡ thì gói lại...).
3. Món nào có confidence dưới 0.30 (tức ngưỡng cộng thêm 0.15) thì app nhắc "model không chắc, nhìn lại trước khi bỏ". Mình đặt ngưỡng thấp để ít bỏ sót, và dùng cảnh báo này để bù cho việc báo nhầm khá nhiều.
4. App luôn nhắc rằng model hay bỏ sót thuỷ tinh và vật rất nhỏ, vì đó là điểm yếu đã đo được ở mục 4.

Demo nằm trong `docs/demo/`. Mình chạy app bằng dòng lệnh (`python src/app.py --image ...`, chạy CPU) trên hai ảnh thuộc tập test, tải bản gốc từ đường dẫn trong `annotations.json` của TACO. Thư mục có ảnh kết quả và đoạn hướng dẫn app in ra cho mỗi ảnh:

- [`taco_batch_14_img_537`](docs/demo/taco_batch_14_img_537-ket-qua.jpg): app làm đúng. Nó trả lời "Thấy 2 món: 2 bỏ thùng TÁI CHẾ… 2 × Kim loại", đúng là một cái lon và một cái khoen lon.
- [`taco_batch_14_img_582`](docs/demo/taco_batch_14_img_582-ket-qua.jpg): app làm sai, chính là ảnh ở lỗi 2. App bảo có "6 × Nhựa, 3 × Khác" trong khi phần lớn là chai bia thuỷ tinh, và cảnh báo "không chắc" chỉ bắt được 2 món. Mình để ảnh này vào demo vì đây đúng là kiểu sai người dùng sẽ gặp.

![Demo app chạy đúng](docs/demo/taco_batch_14_img_537-ket-qua.jpg)

Giao diện web (`python src/app.py`) mình đã chạy thử, mở được ở `http://127.0.0.1:7860`. Ảnh [`docs/notebook-demo.png`](docs/notebook-demo.png) là cùng logic đó chạy ngay trong notebook.

## 6. Thử nghiệm thêm (tuỳ chọn)

Mình chỉ đổi một thứ là cỡ ảnh, từ 640 lên 1024. Split, seed, model gốc và số epoch giữ nguyên, và mình quyết định chọn bản nào dựa trên val. Chi tiết ở [`docs/experiments.md`](docs/experiments.md).

| bản | đổi gì | val mAP50 | val F1 @0.15 | val sai số đếm | test mAP50 | test F1 | thời gian train |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 | imgsz 640, batch 16 | 0.254 | 0.324 | 3.36 | 0.199 | 0.316 | 23 phút |
| v2 (bản nộp) | imgsz 1024, batch 8 | 0.314 | 0.374 | 2.91 | 0.272 | 0.358 | 62 phút |

v2 tốt hơn ở mọi chỉ số trên val nên mình chọn v2, chấp nhận thời gian train gấp gần ba lần. Trên test, recall tăng ở các loại có nhiều vật nhỏ (kim loại 0.39 → 0.50, nhựa 0.47 → 0.53), đúng như mình mong khi tăng độ phân giải. Riêng thuỷ tinh vẫn đứng yên ở 0.05, nên mình nghĩ vấn đề của thuỷ tinh nằm ở dữ liệu chứ không phải ở độ phân giải.

Có một điều mình cần nói thẳng: tập test đã được đo cả sau v1 lẫn sau v2. Lý do mình chuyển sang 1024 là chuyện vật nhỏ, mình đã nghĩ tới từ trước khi xem test, và quyết định cuối cùng dựa trên val. Nhưng mình vẫn ghi ra để người đọc tự đánh giá. Ngoài ra, output gốc của lượt v1 bị ghi đè khi mình chạy v2; số của v1 trong bảng được chép lại từ các file output của lượt đó trước khi bị ghi đè. Muốn chạy lại v1 thì chỉ cần đặt `IMGSZ = 640` và `BATCH = 16` trong notebook.

## 7. Hạn chế và bước tiếp

Nếu đem app ra căng tin ngay bây giờ, mình đoán nó sẽ hỏng ở mấy chỗ sau:

- Model chỉ mới thấy rác ngoài trời ở nước ngoài, chưa thấy khay cơm, hộp xốp, ly trà sữa hay túi nilon ở Việt Nam. Mình chưa đo được app chạy ở căng tin ra sao, và nhiều khả năng kém hơn số ở mục 4.
- Thuỷ tinh gần như luôn bị bỏ sót hoặc nhận nhầm (recall 0.05), vật nhỏ cũng hay bị sót.
- Một món có thể bị đếm thành nhiều món khi các box khác loại chồng lên nhau (lỗi 3).
- Chân hay giày của người dùng lọt vào khung hình có thể bị tính là rác.
- Thế nào là "tái chế được" còn tuỳ đơn vị thu gom. Cách mình gộp lớp là một lựa chọn, mình chưa hỏi lại bên thu gom rác của trường.

Nếu có thêm một tuần, mình sẽ làm theo thứ tự này:

1. Tự chụp 200–300 ảnh rác ở căng tin và ký túc xá, chia thành 4–6 buổi chụp khác nhau. Mỗi buổi là một nguồn; giữ nguyên 1–2 buổi làm test. Gán nhãn nháp bằng chính model hiện tại (có sẵn ô cuối notebook), sau đó sửa tay toàn bộ và rà kỹ từng ảnh test. Con số đo trên ảnh tự chụp mới thật sự trả lời được câu hỏi app có dùng được hay không.
2. Đổi sang 3 nhóm theo cách phân loại của Luật Bảo vệ môi trường 2020: tái chế được, thực phẩm, còn lại. Hiện test có 164 lần nhầm loại; nếu gộp nhựa, giấy, kim loại và thuỷ tinh thành một nhóm thì nhầm lẫn giữa chúng không còn là lỗi nữa, vì đằng nào cũng vào cùng một thùng. Cách chia này cũng khớp với thùng ngoài đời hơn. Nhóm thực phẩm thì phải lấy từ ảnh tự chụp, vì TACO gần như không có.
3. Bỏ hai lớp "Shoe" và "Unlabeled litter" khỏi nhãn, thử thêm `agnostic_nms`, và chọn trên val.
4. So với một model zero-shot làm mốc (YOLO-World hoặc Grounding DINO với prompt kiểu "plastic bottle, can, paper..."), chốt cấu hình cả hai trên val rồi đo trên cùng tập test.

## 8. Cách chạy lại

**Train và đo trên Kaggle.** Notebook [`src/lab18.ipynb`](src/lab18.ipynb) chạy trọn từ đầu đến cuối: chuẩn bị dữ liệu, train, chọn ngưỡng trên val, đo test, xuất ảnh lỗi rồi đóng gói kết quả.

1. Tạo notebook mới trên Kaggle, vào *File → Import notebook* và chọn `src/lab18.ipynb`.
2. *Add Input*: thêm output của notebook `ossamaelhakk/taco-trash-dataset-d-tection-segmentation` (có thư mục `taco_yolo/`). Notebook tự tìm `data.yaml`, hoặc bạn có thể đặt đường dẫn vào biến `TACO_YOLO` ở ô 1. Dùng bản gốc `kneroma/tacotrashdataset` (có `annotations.json`) cũng chạy được.
3. Trong *Settings*: chọn GPU T4 và bật Internet. Cần Internet để cài ultralytics, tải weights, và tải `annotations.json` gốc để khôi phục batch.
4. *Run All*, mất khoảng 70 phút. Xong thì tải `submit.zip` ở tab Output, giải nén `models/` và `docs/` vào gốc repo.

Các cấu hình nằm ở ô 0: `IMGSZ = 1024`, `BATCH = 8`, `EPOCHS = 80`, `SEED = 0`, `VAL_BATCHES = ["batch_3", "batch_10"]`, `TEST_BATCHES = ["batch_7", "batch_14"]`. Chạy lại có thể ra số hơi khác một chút vì GPU không hoàn toàn tất định.

**Chạy app trên máy (CPU cũng được).** Trọng số `models/final.pt` và ngưỡng `models/conf.txt` đã có sẵn trong repo.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python src/app.py                                   # web: mở http://127.0.0.1:7860
python src/app.py --image duong/dan/anh.jpg         # dòng lệnh: in hướng dẫn, lưu ảnh kết quả vào docs/demo/
```

Trên Windows, nếu tên thư mục repo dài quá thì nên tạo môi trường trong `%TEMP%` như hướng dẫn trong [README](README.md#môi-trường-python-trên-windows).

**Kiểm định dạng bài nộp:**

```sh
python verify.py
```
