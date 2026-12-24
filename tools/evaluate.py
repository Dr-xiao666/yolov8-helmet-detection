# -*- coding: utf-8 -*-
"""
在 test 划分上评估模型，输出逐类指标表（可直接贴进论文/答辩 PPT）

用法: python tools/evaluate.py
      python tools/evaluate.py --weights runs/helmet_yolov8s/weights/best.pt --split test
"""
import argparse
import os

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "yolo_dataset", "data.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "runs", "helmet_yolov8s", "weights", "best.pt"))
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001, help="评估用低阈值(算 PR 曲线需要)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    model = YOLO(a.weights)
    m = model.val(data=a.data, split=a.split, imgsz=a.imgsz, conf=a.conf,
                  device="0", plots=True, project=os.path.join(ROOT, "runs"),
                  name=f"eval_{a.split}")

    names = model.names
    lines = []
    lines.append(f"| 类别 | 精确率 P | 召回率 R | mAP50 | mAP50-95 |")
    lines.append("|---|---|---|---|---|")
    for i, cname in enumerate(m.box.ap_class_index):
        cls_name = names[cname] if isinstance(cname, int) else names[int(cname)]
        p, r, ap50, ap = m.box.p[i], m.box.r[i], m.box.ap50[i], m.box.ap[i]
        lines.append(f"| {cls_name} | {p:.4f} | {r:.4f} | {ap50:.4f} | {ap:.4f} |")
    lines.append(f"| **all** | {m.box.mp:.4f} | {m.box.mr:.4f} | {m.box.map50:.4f} | {m.box.map:.4f} |")

    table = "\n".join(lines)
    print("\n" + table + "\n")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(table + "\n")
        print(f"[i] 指标表已保存 {a.out}")
    print(f"[i] 图表目录: {m.save_dir}")


if __name__ == "__main__":
    main()
