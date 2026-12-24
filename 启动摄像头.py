# -*- coding: utf-8 -*-
"""
摄像头实时安全帽佩戴监测
=========================
把训练好的 YOLOv8 权重接到摄像头上，做"实时看画面 -> 判佩戴状态 -> 抓拍留证 -> 统计报警"。

功能:
  1. 实时检测: 绿色=安全帽 / 橙色=非安全帽(鸭舌帽、毛线帽等) / 红色=未戴帽子
  2. 目标跟踪: 跨类别去重、连续确认、短时遮挡重连
  3. 帽子类型校验: 戴了东西还要判断是不是工地安全帽(CLIP 双判据), 普通帽子单独标橙
  4. 违规抓拍: 未戴帽子/非安全帽持续 N 帧才判定, 自动存图到 runs/camera/violations/
  5. 声音报警: Windows 蜂鸣提示(可 --no-alarm 关闭)
  6. 实时看板: FPS / 推理耗时 / 当前人数 / 当前违规 / 待确认
  7. 视频录制: --record 把带框画面存成 mp4
  8. 无界面模式: --no-window, 适合远程/无显示器机器

用法:
    # 默认摄像头(0)实时监测
    python 启动摄像头.py
    # 指定摄像头 + 分辨率
    python 启动摄像头.py --source 1 --width 1280 --height 720
    # 网络摄像头(RTSP/HTTP MJPEG)
    python 启动摄像头.py --source "rtsp://USER:PASSWORD@camera.example.com:554/Streaming/Channels/101"
    # 用视频文件模拟摄像头(便于演示/答辩)
    python 启动摄像头.py --source site.mp4
    # 无界面后台跑并录像
    python 启动摄像头.py --no-window --record
    # 先看看机器上有几个摄像头
    python 启动摄像头.py --list-cameras

快捷键(窗口内):
    q / ESC  退出        s  手动截图       空格  暂停/继续
    r        重置统计    m  镜像开关        a  报警开关

产物:
    runs/camera/violations/   违规抓拍图(带时间戳)
    runs/camera/snapshots/    手动截图
    runs/camera/records/      录制视频
    runs/camera/violations.csv 违规明细
    runs/camera/sessions.csv   每次运行的汇总
"""
import argparse
import csv
import os
import sys
import threading
import time
from datetime import datetime

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"   # 屏蔽摄像头探测时的后端告警

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except Exception:  # 没装 Pillow 就退回英文标签
    _HAS_PIL = False

try:
    cv2.setLogLevel(0)      # 静默 OpenCV 后端告警(探测摄像头时会刷一屏)
except Exception:
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))

# 权重查找顺序: 训练产物目录优先, 兼容 runs/ 布局
WEIGHT_CANDIDATES = [
    os.path.join(ROOT, "运行结果", "helmet_yolov8s", "weights", "best.pt"),
    os.path.join(ROOT, "runs", "helmet_yolov8s", "weights", "best.pt"),
    os.path.join(ROOT, "best.pt"),
]

OUT_DIR = os.path.join(ROOT, "runs", "camera")
VIOL_DIR = os.path.join(OUT_DIR, "violations")
SNAP_DIR = os.path.join(OUT_DIR, "snapshots")
REC_DIR = os.path.join(OUT_DIR, "records")
VIOL_CSV = os.path.join(OUT_DIR, "violations.csv")
SESSION_CSV = os.path.join(OUT_DIR, "sessions.csv")

# 判定状态 -> (BGR 颜色, 中文标签)
#   安全帽        绿：YOLO 判为戴了东西，且 CLIP 校验确认是硬质安全帽
#   非安全帽      橙：YOLO 判为戴了东西，但校验发现是鸭舌帽/毛线帽等 -> 同样算违规
#   未戴帽子        红：YOLO 判为头部没有遮挡
CLS_STYLE = {
    "helmet": ((86, 200, 86), "安全帽"),
    "no_helmet": ((60, 60, 235), "未戴帽子"),
    "other_hat": ((40, 165, 255), "非安全帽"),
    "pending": ((190, 162, 95), "待确认"),
}


def state_style(track):
    """根据跟踪目标给出 (颜色, 标签)"""
    if track.cls_name == "no_helmet" or track.bare:
        return CLS_STYLE["no_helmet"], "no_helmet"
    if track.pending:
        return CLS_STYLE["pending"], "pending"
    if track.hat_bad:
        return CLS_STYLE["other_hat"], "other_hat"
    return CLS_STYLE["helmet"], "helmet"


def pick_weights(explicit=None):
    if explicit:
        return explicit
    for p in WEIGHT_CANDIDATES:
        if os.path.isfile(p):
            return p
    return WEIGHT_CANDIDATES[0]


def imwrite_u(path, img):
    """中文路径安全写图"""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok:
        buf.tofile(path)
    return ok


def crop_of(frame, box, pad=0.15):
    """按框裁出头部（含少量边距），给帽子类型校验器用"""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
    c, d = min(W, int(x2 + px)), min(H, int(y2 + py))
    if c - a < 12 or d - b < 12:
        return None
    return frame[b:d, a:c].copy()


# --------------------------------------------------------------------------- #
# 中文文字渲染 (cv2.putText 不支持中文, 用 PIL 生成字形掩膜再贴回 BGR 图)
# --------------------------------------------------------------------------- #
class TextRenderer:
    def __init__(self):
        self.path = self._find_font()
        self._fonts = {}
        self._masks = {}

    @staticmethod
    def _find_font():
        cands = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]
        for p in cands:
            if os.path.isfile(p):
                return p
        return ""

    def font(self, size):
        f = self._fonts.get(size)
        if f is None:
            try:
                f = ImageFont.truetype(self.path, size) if self.path else ImageFont.load_default()
            except Exception:
                f = ImageFont.load_default()
            self._fonts[size] = f
        return f

    def mask(self, text, size):
        key = (text, size)
        m = self._masks.get(key)
        if m is not None:
            return m
        font = self.font(size)
        try:
            l, t, r, b = font.getbbox(text)
        except Exception:
            l, t, r, b = 0, 0, max(1, len(text) * size // 2), size
        w, h = max(1, r - l), max(1, b - t)
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).text((-l, -t), text, font=font, fill=255)
        m = np.array(im)
        if len(self._masks) > 400:      # 简单防膨胀
            self._masks.clear()
        self._masks[key] = m
        return m

    def put(self, img, text, org, color, size=18, bg=None, pad=4):
        """org = 文字框左上角; 返回文字框右下角"""
        if _HAS_PIL:
            m = self.mask(text, size)
        else:
            m = None
        if m is None:
            cv2.putText(img, text, (org[0], org[1] + size), cv2.FONT_HERSHEY_SIMPLEX,
                        size / 32.0, color, 1, cv2.LINE_AA)
            return org[0] + len(text) * size // 2, org[1] + size

        h, w = m.shape[:2]
        H, W = img.shape[:2]
        x = min(max(0, org[0]), max(0, W - w))
        y = min(max(0, org[1]), max(0, H - h))
        if bg is not None:
            cv2.rectangle(img, (x - pad, y - pad), (x + w + pad, y + h + pad), bg, -1)
        roi = img[y:y + h, x:x + w]
        alpha = (m.astype(np.float32) / 255.0)[..., None]
        roi[:] = (roi.astype(np.float32) * (1 - alpha) +
                  np.array(color, dtype=np.float32) * alpha).astype(np.uint8)
        return x + w + pad, y + h + pad

    def size(self, text, size):
        if _HAS_PIL:
            h, w = self.mask(text, size).shape[:2]
            return w, h
        return len(text) * size // 2, size


TR = TextRenderer()


def draw_panel(img, stats, fps, infer_ms, alarm_on, mirror_on):
    """左上角信息看板 + 右上角报警状态"""
    H, W = img.shape[:2]
    pw = int(min(400, W * 0.52))
    ph = int(max(96, min(126, H * 0.28)))

    roi = img[0:ph, 0:pw]
    overlay = np.zeros_like(roi)
    cv2.addWeighted(roi, 0.25, overlay, 0.75, 0, roi)   # 压暗, 提高可读性
    cv2.rectangle(img, (0, 0), (pw, ph), (70, 70, 70), 1)

    pad = 10
    s_title = max(15, int(ph * 0.15))
    s_line = max(13, int(ph * 0.125))
    y = pad
    current = stats["cur_ok"] + stats["cur_other"] + stats["cur_bad"] + stats.get("cur_pending", 0)
    TR.put(img, f"实时监测    当前人数 {current}", (pad, y), (255, 255, 255), s_title)
    y += int(s_title * 1.55)

    TR.put(img, f"FPS {fps:5.1f}   推理 {infer_ms:4.1f} ms", (pad, y), (200, 220, 255), s_line)
    y += int(s_line * 1.5)

    n_ok, n_other, n_bad = stats["cur_ok"], stats["cur_other"], stats["cur_bad"]
    x2, _ = TR.put(img, f"画面 安全帽 {n_ok}", (pad, y), CLS_STYLE["helmet"][0], s_line)
    x3, _ = TR.put(img, f"非安全帽 {n_other}", (x2 + 10, y), CLS_STYLE["other_hat"][0], s_line)
    TR.put(img, f"未戴帽子 {n_bad}", (x3 + 10, y), CLS_STYLE["no_helmet"][0], s_line)
    y += int(s_line * 1.5)

    TR.put(img, f"当前违规 {n_bad + n_other}   待确认 {stats.get('cur_pending', 0)}",
           (pad, y), (225, 225, 225), s_line)

    # 右上角状态徽标
    if n_bad > 0:
        text, color = "发现未戴帽子", CLS_STYLE["no_helmet"][0]
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), color, 6)   # 全屏红框报警
    elif n_other > 0:
        text, color = "发现非安全帽", CLS_STYLE["other_hat"][0]
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), color, 6)
    elif stats.get("cur_pending"):
        text, color = f"待确认 {stats['cur_pending']}", CLS_STYLE["pending"][0]
    elif not current:
        text, color = "未检测到人员", (135, 125, 110)
    else:
        text, color = "现场正常", CLS_STYLE["helmet"][0]
    tw, th = TR.size(text, s_line)
    bx = W - tw - 24
    cv2.rectangle(img, (bx - 8, 8), (W - 8, 8 + th + 16), color, -1)
    TR.put(img, text, (bx, 14), (255, 255, 255), s_line)

    flags = []
    if alarm_on:
        flags.append("报警 ON")
    if mirror_on:
        flags.append("镜像")
    if flags:
        TR.put(img, " ".join(flags), (10, ph + 6), (180, 180, 180), max(12, s_line - 3))
    return img


# --------------------------------------------------------------------------- #
# 轻量 IoU 跟踪: 让同一个人只被计一次, 避免逐帧重复报警
# --------------------------------------------------------------------------- #
def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


class Track:
    _next = 1

    def __init__(self, box, name, conf):
        self.tid = Track._next
        Track._next += 1
        self.box = box
        self.name = name
        self.conf = conf
        self.hits = 1
        self.streak = 1
        self.bare = False
        self.last_seen = time.monotonic()
        self.missed = 0
        self.counted = False       # 是否已计入"人员"
        self.fired = False         # 是否已产生违规记录
        self.votes = [name]
        self.last_check = -100
        self.pending = True
        self.hat_votes = []        # 帽子类型校验：最近几帧"是否安全帽"的判断
        self.hat_dist = None
        self.hat_bad = False       # 校验判定为"非安全帽"

    @property
    def cls_name(self):
        return "helmet" if self.votes.count("helmet") * 2 > len(self.votes) else "no_helmet"

    def reset_hat(self):
        self.bare = False
        self.hat_votes.clear()
        self.hat_dist = None
        self.hat_bad = False
        self.last_check = -100
        self.pending = True

    def update(self, box, name, conf):
        self.box = box
        self.name = name
        self.conf = conf
        self.hits += 1
        self.streak = 1 if self.missed else self.streak + 1
        self.last_seen = time.monotonic()
        previous = self.cls_name
        if self.missed >= 3:
            self.votes.clear()
            self.reset_hat()
        self.missed = 0
        self.votes = self.votes[-4:] + [name]
        if self.cls_name != previous:
            self.reset_hat()

    def verdict(self, verifier, min_samples=3):
        """-> 'no_helmet' | 'other_hat' | 'ok' | None(还在等校验结果)"""
        self.pending = False
        if self.cls_name == "no_helmet":
            return "no_helmet"
        if verifier is None:
            return "ok"                     # 没开校验就按 YOLO 的结果
        self.bare = self.hat_bad = False
        if len(self.hat_votes) >= min_samples:
            for state in ("no_helmet", "other_hat", "helmet"):
                if self.hat_votes.count(state) * 2 > len(self.hat_votes):
                    self.bare = state == "no_helmet"
                    self.hat_bad = state == "other_hat"
                    return "ok" if state == "helmet" else state
        self.pending = True
        return None


def geometry(a, b):
    """两个中心的距离按平均框宽高归一化，同时比较框的尺度。"""
    w, h = max(1, a[2]-a[0]), max(1, a[3]-a[1])
    u, v = max(1, b[2]-b[0]), max(1, b[3]-b[1])
    dx = (a[0]+a[2]-b[0]-b[2]) / (w+u)
    dy = (a[1]+a[3]-b[1]-b[3]) / (h+v)
    return (dx*dx+dy*dy)**.5, min(w/u, u/w, h/v, v/h)


def unique_heads(dets):
    # 同一头部可能在两个类别各输出一次。保留高分框，保留中心分开的相邻人员。
    kept = []
    for det in sorted(dets, key=lambda x: x[2], reverse=True):
        for box, _, _ in kept:
            dist, scale = geometry(box, det[0])
            if iou(box, det[0]) >= .55 or (dist < .22 and scale >= .5):
                break
        else:
            kept.append(det)
    return kept


class SimpleTracker:
    def __init__(self, iou_thr=.3, max_age=15, dedupe=5.0, min_conf=.45):
        self.iou_thr = iou_thr
        self.max_age = max_age
        self.dedupe = dedupe
        self.min_conf = min_conf
        self.tracks = []

    def update(self, dets):
        dets = unique_heads(dets)
        now = time.monotonic()
        pairs = []
        for j, t in enumerate(self.tracks):
            for i, (box, _, conf) in enumerate(dets):
                overlap = iou(t.box, box)
                dist, scale = geometry(t.box, box)
                if t.missed > self.max_age:
                    # 长遮挡仅允许已确认、位置和大小都很接近的轨迹重连。
                    if now-t.last_seen > self.dedupe or dist > .32 or scale < .65:
                        continue
                elif overlap < self.iou_thr and (dist > .62 or scale < .48):
                    continue
                if conf < self.min_conf and (not t.counted or overlap < .45 or t.missed > 2):
                    continue
                score = overlap + .25*scale - .25*dist + .15*conf - min(.4, .04*t.missed)
                pairs.append((score, j, i))
        # 先匹配最可信的组合，防止旧轨迹抢走其他人的检测框。
        matched, used = set(), set()
        for _, j, i in sorted(pairs, reverse=True):
            if j in matched or i in used:
                continue
            self.tracks[j].update(*dets[i])
            matched.add(j)
            used.add(i)
        for j, t in enumerate(self.tracks):
            if j not in matched:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age or
                       (t.counted and now-t.last_seen <= self.dedupe)]
        for i, det in enumerate(dets):
            if i not in used and det[2] >= self.min_conf:
                self.tracks.append(Track(*det))
        return [t for t in self.tracks if t.missed == 0]


# --------------------------------------------------------------------------- #
# 报警
# --------------------------------------------------------------------------- #
class Alarm:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self._lock = threading.Lock()
        self._last = 0.0

    def beep(self, interval=0.9):
        if not self.enabled:
            return
        now = time.time()
        if now - self._last < interval:
            return
        self._last = now
        threading.Thread(target=self._do, daemon=True).start()

    @staticmethod
    def _do():
        try:
            import winsound
            winsound.Beep(1500, 120)
            time.sleep(0.06)
            winsound.Beep(1100, 160)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# 数据源
# --------------------------------------------------------------------------- #
def open_source(src, width, height, fps_want):
    """返回 (cap, 说明)"""
    is_cam = str(src).isdigit()
    if is_cam:
        idx = int(src)
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        desc = f"摄像头 #{idx}"
        if cap.isOpened():
            if width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps_want:
                cap.set(cv2.CAP_PROP_FPS, fps_want)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # 降低延迟
        return cap, desc

    cap = cv2.VideoCapture(src)
    return cap, os.path.basename(str(src))


def list_cameras(max_idx=5):
    print("[i] 探测本机摄像头 ...")
    found = []
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    for i in range(max_idx):
        cap = cv2.VideoCapture(i, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(i)          # 后端不支持按索引时退回默认
        if cap.isOpened():
            ok, fr = cap.read()
            if ok and fr is not None:
                print(f"  [{i}] 可用  {fr.shape[1]}x{fr.shape[0]}")
                found.append(i)
            else:
                print(f"  [{i}] 可打开但读不到画面(可能被占用)")
        cap.release()
    if not found:
        print("  [!] 没有发现可用摄像头，请检查设备连接/隐私权限")
    return found


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _restore_console_encoding():
    """ultralytics 导入时会把 stdout 改成 utf-8，中文在 GBK 控制台里会乱码，这里改回控制台代码页"""
    if sys.platform != "win32" or not sys.stdout.isatty():
        return
    try:
        import ctypes
        cp = ctypes.windll.kernel32.GetConsoleOutputCP()
        enc = f"cp{cp}" if cp else "utf-8"
        if enc.lower() in ("cp65001", "utf-8", "utf8"):
            return
        sys.stdout.reconfigure(encoding=enc, errors="replace")
        sys.stderr.reconfigure(encoding=enc, errors="replace")
    except Exception:
        pass


def main():
    _restore_console_encoding()
    ap = argparse.ArgumentParser("camera helmet monitor")
    ap.add_argument("--weights", default=None, help="权重路径，默认自动查找 best.pt")
    ap.add_argument("--source", default="0", help="摄像头编号(0/1/...)、RTSP 地址或视频文件")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", default="0", help="0=GPU, cpu=CPU")
    ap.add_argument("--width", type=int, default=1280, help="请求的采集宽度")
    ap.add_argument("--height", type=int, default=720, help="请求的采集高度")
    ap.add_argument("--fps", type=int, default=30, help="请求的采集帧率")
    ap.add_argument("--confirm", type=int, default=5, help="连续多少帧判定为真实人员/违规")
    ap.add_argument("--cooldown", type=float, default=1.0, help="两次抓拍的最小间隔(秒)")
    ap.add_argument("--dedupe", type=float, default=5.0,
                    help="同一位置多少秒内不重复记录(避免遮挡后重复计数), 0=关闭")
    ap.add_argument("--display-width", type=int, default=1000, help="窗口显示宽度, 0=原始尺寸")
    ap.add_argument("--record", action="store_true", help="录制带检测框的视频")
    ap.add_argument("--no-window", action="store_true", help="无界面模式(不弹窗)")
    ap.add_argument("--no-alarm", action="store_true", help="关闭声音报警")
    ap.add_argument("--no-save", action="store_true", help="不保存抓拍与 CSV")
    ap.add_argument("--mirror", default="auto", choices=["auto", "on", "off"], help="镜像画面")
    ap.add_argument("--max-frames", type=int, default=0, help="处理 N 帧后退出(0=不限, 用于自检)")
    ap.add_argument("--show-conf", action="store_true", help="标签上显示置信度(默认只显示状态, 画面更干净)")
    ap.add_argument("--no-verify", action="store_true",
                    help="关闭帽子类型校验(只分戴了/没戴, 不区分是不是安全帽)")
    ap.add_argument("--hat-thresh", type=float, default=None,
                    help="安全帽校验阈值(默认读 models/hardhat_ref.npz, 约 0.27; 调大更宽松)")
    ap.add_argument("--min-hat-px", type=int, default=32,
                    help="头部框小于该像素高度时不做帽子类型校验(远处小目标看不清, 不误判)")
    ap.add_argument("--list-cameras", action="store_true", help="列出可用摄像头后退出")
    args = ap.parse_args()

    if args.list_cameras:
        list_cameras()
        return

    weights = pick_weights(args.weights)
    if not os.path.isfile(weights):
        raise SystemExit(f"[x] 权重不存在: {weights}\n    请先训练，或用 --weights 指定 best.pt")

    if not args.no_save or args.record:
        for d in (VIOL_DIR, SNAP_DIR, REC_DIR):
            os.makedirs(d, exist_ok=True)

    print(f"[i] 权重: {weights}")
    model = YOLO(weights)
    print(f"[i] 类别: {model.names}")

    cap, desc = open_source(args.source, args.width, args.height, args.fps)
    if not cap.isOpened():
        raise SystemExit(f"[x] 打不开视频源: {args.source}\n"
                         f"    摄像头被占用请先关闭其他程序；或运行 python 启动摄像头.py --list-cameras 检查编号")
    real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    print(f"[i] 视频源: {desc}  {real_w}x{real_h}  @{src_fps:.0f}fps")

    if args.mirror == "auto":
        mirror = str(args.source).isdigit()
    else:
        mirror = args.mirror == "on"

    alarm = Alarm(enabled=not args.no_alarm)
    tracker = SimpleTracker(dedupe=args.dedupe, min_conf=args.conf)
    verifier = None
    if not args.no_verify:
        try:
            from hat_verifier import HatVerifier
            verifier = HatVerifier(thresh=args.hat_thresh) if args.hat_thresh else HatVerifier()
            if not verifier.ok:
                verifier = None
                print("[!] 帽子类型校验不可用，疑似安全帽将显示待确认")
        except Exception as e:
            verifier = None
            print(f"[!] 加载帽子校验器失败({e})，疑似安全帽将显示待确认")
    else:
        print("[i] 已关闭帽子类型校验")
    stats = {"cur_ok": 0, "cur_other": 0, "cur_bad": 0,
             "persons": 0, "violations": 0, "v_nohat": 0, "v_other": 0}

    writer = None
    rec_path = ""
    if args.record:
        rec_path = os.path.join(REC_DIR, f"camera_{datetime.now():%Y%m%d_%H%M%S}.mp4")
        w0, h0 = real_w or 640, real_h or 480
        writer = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 max(10, int(src_fps) or 25), (w0, h0))
        print(f"[i] 录制: {rec_path}")

    viol_rows = []

    t_start = datetime.now()
    n_frame = 0
    fps_ema = 0.0
    infer_ema = 0.0
    paused = False
    last_tick = time.time()
    last_fire = 0.0
    consecutive_fail = 0
    window = "Helmet Camera Monitor"

    if not args.no_window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        dw = args.display_width if args.display_width else (real_w or 960)
        dw = min(dw, 1600)
        dh = int(dw * (real_h or 480) / (real_w or 640))
        cv2.resizeWindow(window, dw, dh)

    print("[i] 开始检测（窗口内按 q 退出）" if not args.no_window else "[i] 开始检测（Ctrl+C 退出）")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_fail += 1
                if consecutive_fail > 30:
                    print("[!] 连续读帧失败，退出")
                    break
                time.sleep(0.05)
                continue
            consecutive_fail = 0

            if mirror:
                frame = cv2.flip(frame, 1)

            if not paused:
                t0 = time.time()
                r = model.predict(frame, imgsz=args.imgsz, conf=max(.01, args.conf * .75), iou=args.iou, agnostic_nms=True,
                                  device=args.device, verbose=False)[0]
                infer_ms = (time.time() - t0) * 1000.0
                infer_ema = infer_ms if infer_ema == 0 else infer_ema * 0.85 + infer_ms * 0.15

                dets = []
                for b in r.boxes:
                    name = model.names[int(b.cls[0])]
                    conf = float(b.conf[0])
                    box = tuple(float(v) for v in b.xyxy[0].tolist())
                    dets.append((box, name, conf))

                visible = tracker.update(dets)

                # 初次连续校验，稳定后每五帧复查。出现分歧立刻恢复连续校验。
                if verifier is not None:
                    todo = []
                    for t in visible:
                        if t.box[3] - t.box[1] < args.min_hat_px:
                            t.reset_hat()
                            continue
                        if t.cls_name != "helmet" or t.name != "helmet":
                            continue
                        stable = len(t.hat_votes) >= 3 and len(set(t.hat_votes[-3:])) == 1
                        if n_frame - t.last_check >= (5 if stable else 1):
                            todo.append(t)
                    todo = sorted(todo, key=lambda t: t.last_check)[:12]
                    if todo:
                        crops = [crop_of(frame, t.box) for t in todo]
                        idx = [i for i, c in enumerate(crops) if c is not None]
                        if idx:
                            states, ds, _ps = verifier.judge_states([crops[i] for i in idx])
                            for k, i in enumerate(idx):
                                t = todo[i]
                                t.last_check = n_frame
                                t.hat_votes.append(str(states[k]))
                                if len(t.hat_votes) > 5:
                                    t.hat_votes.pop(0)
                                t.hat_dist = float(ds[k])

                # 人数、绘制和报警使用同一份确认名单，丢失目标只保留匹配记录。
                active = [t for t in visible if t.counted or t.streak >= args.confirm]
                # 计数 + 违规判定
                for t in active:
                    # 显示状态每帧更新。去重只限制报警和抓拍。
                    verdict = t.verdict(verifier, min_samples=3)
                    if verifier is None and not args.no_verify and verdict == "ok":
                        t.pending = True
                        verdict = None
                    if not t.counted:
                        t.counted = True
                        stats["persons"] += 1

                    if t.fired or t.streak < args.confirm:
                        continue
                    if verdict in (None, "ok"):    # None = 校验样本还不够, 再等等
                        continue

                    t.fired = True
                    stats["violations"] += 1
                    if verdict == "no_helmet":     # 头上什么都没戴
                        stats["v_nohat"] += 1
                        status = "未戴帽子"
                    else:                          # 戴了, 但不是安全帽
                        stats["v_other"] += 1
                        status = "佩戴非安全帽"
                    alarm.beep()
                    now = time.time()
                    save_shot = (not args.no_save) and (now - last_fire >= args.cooldown)
                    shot = ""
                    if save_shot:
                        last_fire = now
                        shot = os.path.join(VIOL_DIR, f"{datetime.now():%Y%m%d_%H%M%S}_id{t.tid}.jpg")
                    viol_rows.append({
                        "时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "来源": desc,
                        "目标ID": t.tid,
                        "置信度": f"{t.conf:.3f}",
                        "连续帧": t.streak,
                        "安全帽距离": f"{t.hat_dist:.3f}" if t.hat_dist is not None else "",
                        "截图": os.path.basename(shot) if shot else "",
                        "状态": status,
                    })
                    if shot:
                        save_violation(frame, t, shot, status)

                stats["cur_pending"] = sum(t.pending for t in active)
                stats["cur_ok"] = sum(state_style(t)[1] == "helmet" for t in active)
                stats["cur_other"] = sum(state_style(t)[1] == "other_hat" for t in active)
                stats["cur_bad"] = sum(state_style(t)[1] == "no_helmet" for t in active)

                # 画框
                H = frame.shape[0]
                for t in active:
                    (color, zh), state = state_style(t)
                    x1, y1, x2, y2 = [int(v) for v in t.box]
                    bw, bh = x2 - x1, y2 - y1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color,
                                  3 if state != "helmet" else 2)
                    if bh < 16 or bw < 16:      # 太小就不贴标签, 免得糊成一团
                        continue
                    s = int(max(11, min(H * 0.042, bh * 0.62)))   # 字号跟随框大小
                    label = f"{zh} {t.conf:.2f}" if (args.show_conf and bh >= 40) else zh
                    tw, th = TR.size(label, s)
                    if y1 - th - 8 >= 0:
                        ty = y1 - th - 8
                    elif y2 + th + 8 <= H:
                        ty = y2 + 4
                    else:
                        ty = y1 + 2
                    lx = max(0, min(x1, frame.shape[1] - tw - 12))   # 贴边时整体左移, 别被裁掉
                    cv2.rectangle(frame, (lx, ty), (lx + tw + 10, ty + th + 6), color, -1)
                    TR.put(frame, label, (lx + 5, ty + 3), (255, 255, 255), s)

            # FPS
            now = time.time()
            dt = now - last_tick
            last_tick = now
            if dt > 0:
                inst = 1.0 / dt
                fps_ema = inst if fps_ema == 0 else fps_ema * 0.85 + inst * 0.15

            frame = draw_panel(frame, stats, fps_ema, infer_ema, alarm.enabled, mirror)
            if paused:
                TR.put(frame, "已暂停 (空格继续)", (frame.shape[1] // 2 - 90, frame.shape[0] - 46),
                       (0, 220, 255), max(16, int(frame.shape[0] * 0.045)))

            if writer is not None:
                if frame.shape[1] != (real_w or frame.shape[1]) or frame.shape[0] != (real_h or frame.shape[0]):
                    writer.write(cv2.resize(frame, (real_w or frame.shape[1], real_h or frame.shape[0])))
                else:
                    writer.write(frame)

            n_frame += 1

            if not args.no_window:
                disp = frame
                if args.display_width and frame.shape[1] > args.display_width:
                    k = args.display_width / frame.shape[1]
                    disp = cv2.resize(frame, (args.display_width, int(frame.shape[0] * k)))
                cv2.imshow(window, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    paused = not paused
                elif key == ord("s"):
                    p = os.path.join(SNAP_DIR, f"{datetime.now():%Y%m%d_%H%M%S}.jpg")
                    if not args.no_save and imwrite_u(p, frame):
                        print(f"[i] 截图: {p}")
                elif key == ord("r"):
                    stats.update(dict.fromkeys(stats, 0))
                    tracker = SimpleTracker(dedupe=args.dedupe, min_conf=args.conf)
                    print("[i] 统计已重置")
                elif key == ord("m"):
                    mirror = not mirror
                elif key == ord("a"):
                    alarm.enabled = not alarm.enabled
                    print(f"[i] 报警 {'开启' if alarm.enabled else '关闭'}")

            if args.max_frames and n_frame >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("\n[i] 用户中断")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    # 落盘
    t_end = datetime.now()
    if viol_rows and not args.no_save:
        new = not os.path.isfile(VIOL_CSV)
        with open(VIOL_CSV, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(viol_rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(viol_rows)
        print(f"[i] 违规记录 {len(viol_rows)} 条 -> {VIOL_CSV}")

    if not args.no_save and n_frame:
        row = {
            "开始时间": t_start.strftime("%Y-%m-%d %H:%M:%S"),
            "结束时间": t_end.strftime("%Y-%m-%d %H:%M:%S"),
            "时长秒": round((t_end - t_start).total_seconds(), 1),
            "视频源": desc,
            "处理帧数": n_frame,
            "平均FPS": round(fps_ema, 1),
            "平均推理ms": round(infer_ema, 1),
            "累计确认轨迹数": stats["persons"],
            "违规数": stats["violations"],
            "未戴帽子数": stats["v_nohat"],
            "非安全帽数": stats["v_other"],
            "违规率%": round(100.0 * stats["violations"] / stats["persons"], 1) if stats["persons"] else 0.0,
        }
        new = not os.path.isfile(SESSION_CSV)
        with open(SESSION_CSV, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"[i] 本次汇总 -> {SESSION_CSV}")

    print(f"[i] 结束: {n_frame} 帧, 累计确认轨迹 {stats['persons']}, 违规 {stats['violations']}")
    if rec_path and writer is not None:
        print(f"[i] 录像: {rec_path}")


def save_violation(frame, track, path, status="未戴帽子"):
    """保存违规抓拍：在副本上画粗框 + 时间水印，便于留证"""
    img = frame.copy()
    color = CLS_STYLE["other_hat"][0] if status == "佩戴非安全帽" else CLS_STYLE["no_helmet"][0]
    x1, y1, x2, y2 = [int(v) for v in track.box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 4)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    s = max(14, int(img.shape[0] * 0.035))
    TR.put(img, f"{status}  {ts}", (10, img.shape[0] - s - 14),
           (255, 255, 255), s, bg=color, pad=6)
    imwrite_u(path, img)


if __name__ == "__main__":
    main()
