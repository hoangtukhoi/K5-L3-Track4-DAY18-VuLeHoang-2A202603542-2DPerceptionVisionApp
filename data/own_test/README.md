# Tập test thứ hai: 23 ảnh rác từ Openverse

Chỉ dùng để đo model đã chốt (`python src/eval_own.py`), không dùng để train hay chọn ngưỡng.

- `images/`: 23 ảnh, cạnh dài tối đa 1280 px.
- `labels/`: nhãn YOLO, 5 lớp theo `classes.txt` (0 nhua, 1 giay, 2 kim_loai, 3 thuy_tinh, 4 khac), tổng 58 box.
- `review/`: ảnh đã vẽ nhãn để rà.
- `sources.csv`: tác giả, giấy phép và link gốc của từng ảnh.

## Ghi công và giấy phép

Ảnh thuộc về tác giả ghi trong `sources.csv`, chia sẻ theo đúng giấy phép ghi ở đó: CC BY 2.0, CC BY-SA 2.0, CC BY-SA 4.0, CC0 1.0 hoặc Public Domain Mark 1.0. Ảnh được thu nhỏ; ngoài ra không chỉnh sửa. Nhãn trong `labels/` do bài lab này tạo ra.
