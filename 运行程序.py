# -*- coding: utf-8 -*-
"""
安全帽佩戴检测 —— 推理/演示脚本
================================
对应"检测安全帽 -> 判断佩戴状态 -> 生成违规记录"的流程。

用法:
    # 单张图片
    python 运行程序.py --source test.jpg
    # 整个文件夹
    python 运行程序.py --source dataset/images --conf 0.5
    # 视频文件
    python 运行程序.py --source site.mp4 --save-video
    # 摄像头实时(0 = 默认摄像头)
    python 运行程序.py --source 0 --show
    # 用验证集批量评估并导出违规清单
    python 运行程序.py --source yolo_dataset/images/val --log violations.csv

说明:
  - 权重默认 runs/helmet_yolov8s/weights/best.pt
  - 中文路径安全(cv2.imread/imwrite 在 Windows 下不支持中文，这里用 imdecode/imencode)
"""
import argparse
import csv
import os
import time
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.abspath(__file__))

# 权重查找顺序：训练产物目录优先，兼容 runs/ 布局与根目录
_WEIGHT_CANDIDATES = [
    os.path.join(ROOT, "运行结果", "helmet_yolov8s", "weights", "best.pt"),
    os.path.join(ROOT, "runs", "helmet_yolov8s", "weights", "best.pt"),
    os.path.join(ROOT, "best.pt"),
]
DEFAULT_WEIGHTS = next((p for p in _WEIGHT_CANDIDATES if os.path.isfile(p)), _WEIGHT_CANDIDATES[0])

# 判定状态 -> (BGR 颜色, 中文名, 英文名)   B 通道在前
STATE_STYLE = {
    "helmet": ((80, 200, 80), "安全帽", "helmet"),        # 绿
    "other_hat": ((40, 165, 255), "非安全帽", "other_hat"),  # 橙：戴了但不是工地安全帽
    "no_helmet": ((50, 50, 220), "未戴帽子", "no_helmet"),   # 红
}
CLS_STYLE = {          # 兼容旧代码里的两分类调用
    "helmet": (STATE_STYLE["helmet"][0], STATE_STYLE["helmet"][1]),
    "no_helmet": (STATE_STYLE["no_helmet"][0], STATE_STYLE["no_helmet"][1]),
}

# ---------------- 中文标签渲染（cv2.putText 不支持中文） ----------------
_FONT = None


def _font():
    global _FONT
    if _FONT is None:
        _FONT = False
        for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
                  "/System/Library/Fonts/PingFang.ttc"):
            if os.path.isfile(p):
                try:
                    from PIL import ImageFont
                    _FONT = ImageFont.truetype(p, 18)
                    break
                except Exception:
                    pass
    return _FONT


def put_cn(img, text, org, color, size=18):
    """画中文标签，失败退回 cv2.putText"""
    f = _font()
    if f:
        from PIL import Image, ImageDraw
        font = f.font_variant(size=size)
        l, t, r_, b = font.getbbox(text)
        w, h = max(1, r_ - l), max(1, b - t)
        mask_im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask_im).text((-l, -t), text, font=font, fill=255)
        m = np.array(mask_im)
        H, W = img.shape[:2]
        x = min(max(0, org[0]), max(0, W - w))
        y = min(max(0, org[1]), max(0, H - h))
        roi = img[y:y + h, x:x + w]
        a = (m.astype(np.float32) / 255.0)[..., None]
        roi[:] = (roi.astype(np.float32) * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)
        return x + w, y + h
    cv2.putText(img, text.encode("ascii", "ignore").decode() or "?", (org[0], org[1] + size),
                cv2.FONT_HERSHEY_SIMPLEX, size / 32, color, 1, cv2.LINE_AA)
    return org[0] + len(text) * size // 2, org[1] + size


def crop_of(img, box, pad=0.15):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
    c, d = min(W, int(x2 + px)), min(H, int(y2 + py))
    if c - a < 12 or d - b < 12:
        return None
    return img[b:d, a:c]


def classify_boxes(model, r, img, verifier):
    """把 YOLO 的检测框整理成 [(box, state, conf)]，state ∈ helmet/other_hat/no_helmet"""
    items = []
    for b in r.boxes:
        name = model.names[int(b.cls[0])]
        conf = float(b.conf[0])
        box = [int(v) for v in b.xyxy[0].tolist()]
        items.append([box, "helmet" if name == "helmet" else "no_helmet", conf])

    if verifier is not None:
        idx = [i for i, it in enumerate(items) if it[1] == "helmet"]
        crops, keep = [], []
        for i in idx:
            if items[i][0][3] - items[i][0][1] < 26:   # 太小的头看不清帽子细节, 不参与判定
                continue
            c = crop_of(img, items[i][0])
            if c is not None:
                crops.append(c)
                keep.append(i)
        if crops:
            states, _d, _p = verifier.judge_states(crops)
            for k, i in enumerate(keep):
                items[i][1] = str(states[k])
    return items


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buf.tofile(path)
    return ok


def draw_panel(img, n_ok, n_bad, n_other=0):
    """在左上角画统计面板"""
    h, w = img.shape[:2]
    ph = int(min(90, h * 0.16))
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (min(w, 360), ph), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    cv2.putText(img, f"SAFE  {n_ok}", (10, int(ph * 0.42)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, STATE_STYLE["helmet"][0], 2, cv2.LINE_AA)
    cv2.putText(img, f"NO HAT  {n_bad}", (10, int(ph * 0.85)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, STATE_STYLE["no_helmet"][0], 2, cv2.LINE_AA)
    if n_other:
        cv2.putText(img, f"OTHER HAT  {n_other}", (120, int(ph * 0.42)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, STATE_STYLE["other_hat"][0], 2, cv2.LINE_AA)
    if n_bad or n_other:
        cv2.putText(img, f"VIOLATION x{n_bad + n_other}", (120, int(ph * 0.85)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, STATE_STYLE["no_helmet"][0], 2, cv2.LINE_AA)
    return img


def infer_image(model, path, args, log_rows=None, verifier=None):
    img = imread_u(path)
    if img is None:
        print(f"[!] 读取失败: {path}")
        return None
    r = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, agnostic_nms=True,
                      device=args.device, verbose=False)[0]
    items = classify_boxes(model, r, img, verifier)
    n_ok = n_bad = n_other = 0
    H = img.shape[0]
    for (x1, y1, x2, y2), state, conf in items:
        color, zh, _ = STATE_STYLE[state]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if state != "helmet" else 2)
        s = int(max(13, min(H * 0.035, (y2 - y1) * 0.6)))
        label = f"{zh}" if (y2 - y1) < 46 else f"{zh} {conf:.2f}"
        tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, s / 32, 1)[0]
        ty = y1 - th - 8 if y1 - th - 8 > 0 else y2 + 4
        lx = max(0, min(x1, img.shape[1] - tw - 10))
        cv2.rectangle(img, (lx, ty), (lx + tw + 8, ty + th + 8), color, -1)
        put_cn(img, label, (lx + 4, ty + 4), (255, 255, 255), s)
        if state == "no_helmet":
            n_bad += 1
        elif state == "other_hat":
            n_other += 1
        else:
            n_ok += 1
    img = draw_panel(img, n_ok, n_bad, n_other)

    if log_rows is not None and (n_bad + n_other) > 0:
        log_rows.append({
            "时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "来源": os.path.basename(path),
            "安全帽": n_ok,
            "非安全帽": n_other,
            "未戴帽子": n_bad,
            "状态": "违规报警",
        })
    return img


def main():
    ap = argparse.ArgumentParser("helmet detection inference")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--source", required=True, help="图片/文件夹/视频路径，或摄像头编号 0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "predict"))
    ap.add_argument("--show", action="store_true", help="实时显示窗口")
    ap.add_argument("--save-video", action="store_true", help="保存视频结果")
    ap.add_argument("--log", default=None, help="违规记录 CSV 路径")
    ap.add_argument("--no-verify", action="store_true",
                    help="关闭帽子类型校验(不区分是否安全帽, 只分戴/没戴)")
    ap.add_argument("--hat-thresh", type=float, default=None, help="安全帽校验阈值(默认 0.28)")
    args = ap.parse_args()

    if not os.path.isfile(args.weights):
        raise SystemExit(f"[x] 权重不存在: {args.weights}\n    请先训练，或用 --weights 指定 best.pt")

    print(f"[i] 加载权重: {args.weights}")
    model = YOLO(args.weights)
    os.makedirs(args.out, exist_ok=True)
    rows = []

    verifier = None
    if not args.no_verify:
        try:
            from hat_verifier import HatVerifier
            verifier = HatVerifier(thresh=args.hat_thresh) if args.hat_thresh else HatVerifier()
            if not verifier.ok:
                verifier = None
        except Exception as e:
            print(f"[!] 帽子校验器不可用({e})，退回两分类")

    src = args.source
    if src.isdigit():  # 摄像头
        cap = cv2.VideoCapture(int(src))
        writer = None
        print("[i] 摄像头实时检测，按 q 退出")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                              iou=args.iou, agnostic_nms=True, device=args.device, verbose=False)[0]
            items = classify_boxes(model, r, frame, verifier)
            n_bad = sum(1 for it in items if it[1] == "no_helmet")
            n_other = sum(1 for it in items if it[1] == "other_hat")
            n_ok = len(items) - n_bad - n_other
            for (x1, y1, x2, y2), state, _c in items:
                cv2.rectangle(frame, (x1, y1), (x2, y2), STATE_STYLE[state][0],
                              3 if state != "helmet" else 2)
            frame = draw_panel(frame, n_ok, n_bad, n_other)
            if args.save_video:
                if writer is None:
                    h, w = frame.shape[:2]
                    vp = os.path.join(args.out, "camera_demo.mp4")
                    writer = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
                writer.write(frame)
            cv2.imshow("Helmet Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    elif os.path.isdir(src):
        files = sorted(f for f in os.listdir(src) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        t0 = time.time()
        for i, fn in enumerate(files, 1):
            out = infer_image(model, os.path.join(src, fn), args, rows, verifier)
            if out is not None and args.save_video is False:
                imwrite_u(os.path.join(args.out, fn), out)
            if i % 50 == 0 or i == len(files):
                print(f"  {i}/{len(files)}  {(time.time()-t0)/i*1000:.1f} ms/img")
        print(f"[i] 结果保存在 {args.out}")

    elif os.path.isfile(src) and os.path.splitext(src)[1].lower() in (".mp4", ".avi", ".mov", ".mkv"):
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = None
        if args.save_video:
            vp = os.path.join(args.out, os.path.splitext(os.path.basename(src))[0] + "_pred.mp4")
            writer = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w0, h0))
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                              iou=args.iou, agnostic_nms=True, device=args.device, verbose=False)[0]
            items = classify_boxes(model, r, frame, verifier)
            n_bad = n_other = n_ok = 0
            Hf = frame.shape[0]
            for (x1, y1, x2, y2), state, _c in items:
                color, zh, _ = STATE_STYLE[state]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if state != "helmet" else 2)
                s = int(max(12, min(Hf * 0.03, (y2 - y1) * 0.6)))
                put_cn(frame, zh, (x1 + 3, max(y1 - s - 6, 2)), color, s)
                n_bad += state == "no_helmet"
                n_other += state == "other_hat"
                n_ok += state == "helmet"
            frame = draw_panel(frame, n_ok, n_bad, n_other)
            n += 1
            if writer:
                writer.write(frame)
            if args.show:
                cv2.imshow("Helmet Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        cap.release()
        if writer:
            writer.release()
            print(f"[i] 视频结果: {vp}")
        cv2.destroyAllWindows()
        print(f"[i] 共处理 {n} 帧")

    else:  # 单图
        out = infer_image(model, src, args, rows, verifier)
        if out is not None:
            dst = os.path.join(args.out, os.path.basename(src))
            imwrite_u(dst, out)
            print(f"[i] 结果: {dst}")

    if args.log and rows:
        new = not os.path.isfile(args.log)
        with open(args.log, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"[i] 违规记录 {len(rows)} 条 -> {args.log}")


if __name__ == "__main__":
    main()
