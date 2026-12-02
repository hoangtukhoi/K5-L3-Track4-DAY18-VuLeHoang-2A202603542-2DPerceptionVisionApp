"""ThungNao: chụp đống rác -> đếm từng loại -> chỉ bỏ vào thùng nào.

Chạy từ gốc repo:
    python src/app.py                         # mở giao diện web Gradio (http://127.0.0.1:7860)
    python src/app.py --image anh.jpg         # chạy CLI, lưu ảnh kết quả vào docs/demo/
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "final.pt"
CONF = float((ROOT / "models" / "conf.txt").read_text().strip())   # ngưỡng chọn trên val
IMGSZ = 1024                     # đúng cỡ ảnh lúc train và lúc đo test
MAX_SIDE = 1280                  # notebook thu ảnh về cạnh dài 1280 trước khi train/đo -> app làm giống
UNSURE_MARGIN = 0.15             # món có conf < CONF + margin bị đánh dấu "kiểm tra lại"

BIN = {
    "nhua": ("Nhựa", "TÁI CHẾ", "tráng sạch, bóp dẹt"),
    "giay": ("Giấy", "TÁI CHẾ", "để khô, gấp gọn"),
    "kim_loai": ("Kim loại", "TÁI CHẾ", "lon, nắp, giấy bạc"),
    "thuy_tinh": ("Thuỷ tinh", "TÁI CHẾ", "cẩn thận vỡ, gói lại"),
    "khac": ("Khác", "CÒN LẠI", "pin, bóng đèn mang tới điểm thu gom riêng"),
}

_model = None


def model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(str(WEIGHTS))
    return _model


def preprocess(image):
    """Giống lúc train/đo: xoay theo EXIF, RGB, thu cạnh dài về MAX_SIDE bằng LANCZOS. Trả về mảng BGR."""
    import numpy as np
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(image)) if isinstance(image, (str, Path)) else Image.fromarray(image)
    img = img.convert("RGB")
    s = MAX_SIDE / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return np.asarray(img)[:, :, ::-1].copy()


def analyze(image):
    """image: đường dẫn hoặc mảng RGB. Trả về (ảnh vẽ box RGB, văn bản hướng dẫn, dict đếm)."""
    r = model().predict(preprocess(image), conf=CONF, imgsz=IMGSZ, verbose=False)[0]
    names = r.names
    cls = [names[int(c)] for c in r.boxes.cls.tolist()]
    conf = r.boxes.conf.tolist()
    counts = Counter(cls)
    unsure = sum(c < CONF + UNSURE_MARGIN for c in conf)
    recycle = sum(n for k, n in counts.items() if BIN[k][1] == "TÁI CHẾ")

    if not cls:
        text = "Không thấy món rác nào. Chụp gần hơn (đống rác chiếm phần lớn khung hình) và đủ sáng."
    else:
        lines = [f"Thấy {len(cls)} món: {recycle} bỏ thùng TÁI CHẾ, {len(cls) - recycle} bỏ thùng CÒN LẠI.", ""]
        for k, n in counts.most_common():
            label, bin_, tip = BIN[k]
            lines.append(f"- {n} × {label} → thùng {bin_} ({tip})")
        if unsure:
            lines += ["", f"⚠ {unsure} món model không chắc (conf < {CONF + UNSURE_MARGIN:.2f}): nhìn lại trước khi bỏ."]
        lines += ["", "Lưu ý: model hay bỏ sót thuỷ tinh và vật rất nhỏ (đầu lọc, khoen lon)."]
        text = "\n".join(lines)
    plotted = r.plot()[:, :, ::-1]   # BGR -> RGB
    return plotted, text, dict(counts)


def cli(image: str, out_dir: Path):
    from PIL import Image
    out_dir.mkdir(parents=True, exist_ok=True)
    vis, text, _ = analyze(image)
    stem = Path(image).stem
    Image.fromarray(vis).save(out_dir / f"{stem}-ket-qua.jpg", quality=90)
    (out_dir / f"{stem}-ket-qua.txt").write_text(f"Ảnh: {Path(image).name} | ngưỡng {CONF} | imgsz {IMGSZ}\n\n{text}\n", encoding="utf-8")
    print(text)
    print(f"\nĐã lưu {out_dir / (stem + '-ket-qua.jpg')}")


def web():
    import gradio as gr

    def run(img):
        if img is None:
            return None, "Chọn hoặc chụp một ảnh."
        vis, text, _ = analyze(img)
        return vis, text

    with gr.Blocks(title="ThungNao") as demo:
        gr.Markdown("# ThungNao · rác này bỏ thùng nào?\nChụp đống rác từ trên xuống, app đếm từng loại và chỉ thùng.")
        with gr.Row():
            inp = gr.Image(type="numpy", label="Ảnh rác", sources=["upload", "webcam"])
            out = gr.Image(label="Model thấy")
        txt = gr.Textbox(label="Hướng dẫn", lines=10)
        gr.Button("Phân loại", variant="primary").click(run, inp, [out, txt])
    demo.launch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="chạy CLI trên một ảnh thay vì mở web")
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo"), help="thư mục lưu kết quả CLI")
    a = ap.parse_args()
    cli(a.image, Path(a.out)) if a.image else web()
