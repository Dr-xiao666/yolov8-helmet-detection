# -*- coding: utf-8 -*-
"""
标签可视化校验：把 yolo_dataset/labels/*.txt 画回图片，检查坐标是否对齐。
用法: python tools/check_labels.py [--n 4] [--split val]
输出: tools/_check/ 下若干带框图片
"""
import argparse
import os
import random

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "yolo_dataset")
COLORS = [(60, 200, 60), (40, 40, 220), (220, 160, 40), (200, 60, 200)]


def imread_unicode(path):
    """cv2.imread 在 Windows 上不支持中文路径"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()

    img_dir = os.path.join(DS, "images", a.split)
    lbl_dir = os.path.join(DS, "labels", a.split)
    out_dir = os.path.join(ROOT, "tools", "_check")
    os.makedirs(out_dir, exist_ok=True)

    names = ["helmet", "no_helmet"]
    y = os.path.join(DS, "data.yaml")
    if os.path.isfile(y):
        import yaml
        d = yaml.safe_load(open(y, encoding="utf-8"))
        names = [d["names"][i] for i in sorted(d["names"])]

    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    random.seed(0)
    picks = random.sample(files, min(a.n, len(files)))
    for fn in picks:
        stem = os.path.splitext(fn)[0]
        img = imread_unicode(os.path.join(img_dir, fn))
        H, W = img.shape[:2]
        lp = os.path.join(lbl_dir, stem + ".txt")
        cnt = 0
        if os.path.isfile(lp):
            for line in open(lp, encoding="utf-8"):
                p = line.split()
                if len(p) < 5:
                    continue
                c = int(p[0])
                xc, yc, bw, bh = map(float, p[1:5])
                x1 = int((xc - bw / 2) * W)
                y1 = int((yc - bh / 2) * H)
                x2 = int((xc + bw / 2) * W)
                y2 = int((yc + bh / 2) * H)
                cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c % len(COLORS)], 2)
                cv2.putText(img, names[c], (x1, max(y1 - 4, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[c % len(COLORS)], 1, cv2.LINE_AA)
                cnt += 1
        cv2.putText(img, f"{fn}  {W}x{H}  objs={cnt}", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        dst = os.path.join(out_dir, "check_" + fn)
        imwrite_unicode(dst, img)
        print("saved", dst, "objs=", cnt)


if __name__ == "__main__":
    main()
