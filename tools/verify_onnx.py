# -*- coding: utf-8 -*-
"""
ONNX 导出校验
==============
回答三个问题（论文/答辩里"部署一致性"这一节需要它）：
  1. 精度掉没掉   —— onnx 与 pt 在同一 test 划分上的 mAP 对比
  2. 结果一致吗   —— 同一批图上逐框比对（数量、坐标、类别）
  3. 快多少       —— pt-GPU / pt-CPU / onnx-CPU 单图耗时

用法:
    python tools/verify_onnx.py
    python tools/verify_onnx.py --split test --n-bench 100
"""
import argparse
import os
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "runs", "helmet_yolov8s", "weights")
DATA = os.path.join(ROOT, "yolo_dataset", "data.yaml")


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def bench(model, imgs, device, n):
    """返回单图平均耗时(ms)，含预处理+推理+后处理"""
    for im in imgs[:5]:  # warmup
        model.predict(im, imgsz=640, conf=0.25, device=device, verbose=False)
    t0 = time.time()
    for im in imgs[:n]:
        model.predict(im, imgsz=640, conf=0.25, device=device, verbose=False)
    return (time.time() - t0) / min(n, len(imgs)) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-bench", type=int, default=100)
    ap.add_argument("--n-cmp", type=int, default=30)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()

    from ultralytics import YOLO

    pt_path, onnx_path = os.path.join(W, "best.pt"), os.path.join(W, "best.onnx")
    for p in (pt_path, onnx_path):
        if not os.path.isfile(p):
            raise SystemExit(f"[x] 缺少 {p}，先运行 train.py 与 export")

    pt = YOLO(pt_path)
    ov = YOLO(onnx_path)

    # ---------- 1. 精度 ----------
    print("\n[1/3] 精度对比（split=%s）" % a.split)
    m_pt = pt.val(data=DATA, split=a.split, imgsz=640, conf=0.001, device="0",
                  plots=False, project=os.path.join(ROOT, "runs"), name=f"onnxcheck_pt_{a.split}")
    m_ov = ov.val(data=DATA, split=a.split, imgsz=640, conf=0.001, device="cpu",
                  plots=False, project=os.path.join(ROOT, "runs"), name=f"onnxcheck_onnx_{a.split}")

    print("\n| 模型 | 设备 | P | R | mAP50 | mAP50-95 |")
    print("|---|---|---|---|---|---|")
    for tag, m, dev in (("best.pt", m_pt, "GPU"), ("best.onnx", m_ov, "CPU")):
        print(f"| {tag} | {dev} | {m.box.mp:.4f} | {m.box.mr:.4f} | {m.box.map50:.4f} | {m.box.map:.4f} |")
    d50 = m_ov.box.map50 - m_pt.box.map50
    d95 = m_ov.box.map - m_pt.box.map
    print(f"\n差值: mAP50 {d50:+.4f}   mAP50-95 {d95:+.4f}")
    ok = abs(d50) <= 0.005 and abs(d95) <= 0.02
    print("判定: " + ("一致，可部署" if ok else "偏差偏大，检查 letterbox / 归一化 / 输入 layout 是否对齐"))
    print("说明: mAP50-95 在 conf=0.001 下评估全部低分框，box 坐标亚像素级抖动就会改变")
    print("      IoU=0.90~0.95 这几个高阈值下的 TP/FP 归属，所以它比 mAP50 敏感得多；")
    print("      逐框一致性(第2步)才是判断部署能否对齐的关键指标。")

    # ---------- 2. 逐框一致性 ----------
    print(f"\n[2/3] 逐框一致性（{a.n_cmp} 张图，conf={a.conf}）")
    src_dir = os.path.join(ROOT, "yolo_dataset", "images", a.split)
    files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(".png"))[:a.n_cmp]
    n_pt = n_ov = n_match = 0
    max_dev = 0.0
    cls_mismatch = 0
    for fn in files:
        img = imread_u(os.path.join(src_dir, fn))
        r1 = pt.predict(img, imgsz=640, conf=a.conf, device="0", verbose=False)[0]
        r2 = ov.predict(img, imgsz=640, conf=a.conf, device="cpu", verbose=False)[0]
        b1 = [(b.xyxy[0].tolist(), int(b.cls[0]), float(b.conf[0])) for b in r1.boxes]
        b2 = [(b.xyxy[0].tolist(), int(b.cls[0]), float(b.conf[0])) for b in r2.boxes]
        n_pt += len(b1)
        n_ov += len(b2)
        used = set()
        for xy, c, _ in b1:
            best, bidx = 0.0, -1
            for j, (xy2, c2, _) in enumerate(b2):
                if j in used:
                    continue
                v = iou(xy, xy2)
                if v > best:
                    best, bidx = v, j
            if best >= 0.9:  # IoU>=0.9 视为同一个框
                used.add(bidx)
                n_match += 1
                if b2[bidx][1] != c:
                    cls_mismatch += 1
                max_dev = max(max_dev, max(abs(p - q) for p, q in zip(xy, b2[bidx][0])))
    print(f"  框数  pt={n_pt}  onnx={n_ov}")
    print(f"  匹配(IoU>=0.9)={n_match}（占 pt 框的 {n_match/max(n_pt,1)*100:.1f}%）")
    print(f"  类别不一致={cls_mismatch}   匹配框最大坐标偏差={max_dev:.3f} px")

    # ---------- 3. 速度 ----------
    print(f"\n[3/3] 单图耗时（{a.n_bench} 张，imgsz=640，含前后处理）")
    imgs = [imread_u(os.path.join(src_dir, f)) for f in files[:max(a.n_bench, a.n_cmp)]]
    t_gpu = bench(pt, imgs, "0", a.n_bench)
    t_cpu = bench(pt, imgs, "cpu", min(a.n_bench, 50))
    t_onnx = bench(ov, imgs, "cpu", a.n_bench)
    print(f"\n| 推理后端 | 设备 | ms/图 | FPS |")
    print("|---|---|---|---|")
    print(f"| PyTorch | GPU (RTX 4060) | {t_gpu:.2f} | {1000/t_gpu:.0f} |")
    print(f"| PyTorch | CPU (i9-14900HX) | {t_cpu:.2f} | {1000/t_cpu:.0f} |")
    print(f"| ONNX Runtime | CPU (i9-14900HX) | {t_onnx:.2f} | {1000/t_onnx:.0f} |")
    print(f"\nONNX 相对 PyTorch-CPU 提速: {t_cpu/t_onnx:.2f}x")


if __name__ == "__main__":
    main()
