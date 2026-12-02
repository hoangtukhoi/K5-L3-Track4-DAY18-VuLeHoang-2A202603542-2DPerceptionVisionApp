"""Đo model đã chốt (models/final.pt, ngưỡng models/conf.txt) trên tập test thứ hai data/own_test/.

Không train, không chọn lại ngưỡng: chỉ đo một lần. Cách ghép giống notebook (cùng lớp, IoU >= 0.5).
Chạy từ gốc repo:  python src/eval_own.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app import CONF, IMGSZ, model, preprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "own_test"
OUT_TXT = ROOT / "docs" / "own-test-metrics.txt"
OUT_ERR = ROOT / "docs" / "own-test-errors"
CLASSES = ["nhua", "giay", "kim_loai", "thuy_tinh", "khac"]
IOU_MATCH = 0.5


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def load_gt(path: Path, w: int, h: int):
    rows = [list(map(float, l.split())) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4))
    r = np.array(rows)
    box = np.stack([(r[:, 1] - r[:, 3] / 2) * w, (r[:, 2] - r[:, 4] / 2) * h,
                    (r[:, 1] + r[:, 3] / 2) * w, (r[:, 2] + r[:, 4] / 2) * h], 1)
    return r[:, 0].astype(int), box


def match(pc, pb, pconf, gc, gb):
    order = np.argsort(-pconf); pc, pb, pconf = pc[order], pb[order], pconf[order]
    ious = iou_matrix(pb, gb); used = np.zeros(len(gc), bool)
    tp = np.zeros(len(CLASSES), int); fp = tp.copy(); fn = tp.copy(); errs = []
    for i in range(len(pc)):
        cand = np.where((gc == pc[i]) & ~used & (ious[i] >= IOU_MATCH))[0] if len(gc) else []
        if len(cand):
            used[cand[np.argmax(ious[i, cand])]] = True; tp[pc[i]] += 1
        else:
            fp[pc[i]] += 1
            best = int(np.argmax(ious[i])) if len(gc) else -1
            if best >= 0 and ious[i, best] >= IOU_MATCH:
                # trùng vật thật: cùng lớp (box thứ hai trên vật đã được khớp) hay khác lớp
                kind = "trung_lap" if gc[best] == pc[i] else "sai_lop"
            else:
                kind = "bao_nham"
            errs.append((kind, CLASSES[pc[i]], float(pconf[i]), pb[i]))
    for j in np.where(~used)[0]:
        fn[gc[j]] += 1; errs.append(("bo_sot", CLASSES[gc[j]], None, gb[j]))
    cnt_err = int(np.abs(np.bincount(pc, minlength=len(CLASSES)) - np.bincount(gc, minlength=len(CLASSES))).sum())
    return tp, fp, fn, cnt_err, errs


def main():
    OUT_ERR.mkdir(parents=True, exist_ok=True)
    per = np.zeros((3, len(CLASSES)), int); cerr = []; rows = []; n_correct_img = 0
    for ip in sorted((DATA / "images").glob("*.jpg")):
        bgr = preprocess(str(ip)); h, w = bgr.shape[:2]
        r = model().predict(bgr, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
        pc = r.boxes.cls.cpu().numpy().astype(int); pconf = r.boxes.conf.cpu().numpy(); pb = r.boxes.xyxy.cpu().numpy()
        gc, gb = load_gt(DATA / "labels" / f"{ip.stem}.txt", w, h)
        tp, fp, fn, ce, errs = match(pc, pb, pconf, gc, gb)
        per += np.stack([tp, fp, fn]); cerr.append(ce); n_correct_img += int(ce == 0 and not errs)
        for k, c, cf, _ in errs:
            rows.append(dict(file=ip.name, kind=k, cls=c, conf="" if cf is None else round(cf, 3)))
        if errs:   # vẽ ảnh lỗi: xanh lá = nhãn thật, đỏ = báo nhầm/sai lớp, vàng = bỏ sót
            im = Image.fromarray(bgr[:, :, ::-1].copy()); d = ImageDraw.Draw(im)
            f = ImageFont.load_default(size=max(16, w // 45))
            for c, b in zip(gc, gb):
                d.rectangle(list(b), outline=(0, 200, 0), width=3)
            for k, c, cf, b in errs:
                col = (255, 210, 0) if k == "bo_sot" else (255, 40, 40)
                d.rectangle(list(b), outline=col, width=4)
                d.text((b[0] + 4, b[1] + 2), f"{k}:{c}" + (f" {cf:.2f}" if cf is not None else ""), fill=col, font=f,
                       stroke_width=2, stroke_fill="black")
            im.save(OUT_ERR / ip.name, quality=85)

    TP, FP, FN = per.sum(1)
    P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1); F1 = 2 * P * R / max(P + R, 1e-9)
    lines = [
        f"Tập: data/own_test ({len(cerr)} ảnh, {int(TP + FN)} box) | model: models/final.pt | ngưỡng {CONF} (chọn trên val TACO) | imgsz {IMGSZ} | IoU khớp {IOU_MATCH}",
        f"Precision = {P:.3f}, Recall = {R:.3f}, F1 = {F1:.3f}, sai_so_dem_moi_anh = {np.mean(cerr):.2f}  (TP={TP} FP={FP} FN={FN})",
        f"Ảnh app đếm đúng hoàn toàn (không lỗi nào): {n_correct_img}/{len(cerr)}",
        "", "Theo lớp:", f"{'':10s}{'TP':>4s}{'FP':>4s}{'FN':>4s}{'P':>7s}{'R':>7s}",
    ]
    for i, c in enumerate(CLASSES):
        tp, fp, fn = per[:, i]
        lines.append(f"{c:10s}{tp:4d}{fp:4d}{fn:4d}{tp / max(tp + fp, 1):7.3f}{tp / max(tp + fn, 1):7.3f}")
    txt = "\n".join(lines)
    OUT_TXT.write_text(txt + "\n", encoding="utf-8")
    with open(ROOT / "docs" / "own-test-errors.csv", "w", newline="", encoding="utf-8") as fp_:
        wr = csv.DictWriter(fp_, fieldnames=["file", "kind", "cls", "conf"]); wr.writeheader(); wr.writerows(rows)
    print(txt)


if __name__ == "__main__":
    main()
