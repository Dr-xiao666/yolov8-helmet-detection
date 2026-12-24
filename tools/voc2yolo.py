# -*- coding: utf-8 -*-
"""
VOC(XML) -> YOLO(txt) 数据集转换脚本
=====================================
适配 YOLOv8 (Ultralytics 8.x) 训练格式。

标签格式:  class_id  x_center  y_center  width  height   (全部归一化到 0~1)

用法:
    python tools/voc2yolo.py                    # 使用下方默认配置
    python tools/voc2yolo.py --copy             # 复制图片(默认用硬链接，几乎不占额外空间)
    python tools/voc2yolo.py --keep-person      # 保留 person 类(3类)

输出目录结构:
    yolo_dataset/
        images/{train,val,test}/*.png
        labels/{train,val,test}/*.txt
        data.yaml
"""
import argparse
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter

# ----------------------------------------------------------------------------
# 默认配置
# ----------------------------------------------------------------------------
SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_IMG_DIR = os.path.join(SRC_ROOT, "dataset", "images")
DEFAULT_XML_DIR = os.path.join(SRC_ROOT, "dataset", "annotations")
DEFAULT_OUT_DIR = os.path.join(SRC_ROOT, "yolo_dataset")

# 原始类别 -> YOLO 类别名。None 表示丢弃该类。
# head = 未戴安全帽的头部(裸头)，映射为 no_helmet
CLASS_MAP = {
    "helmet": "helmet",      # 0 已佩戴
    "head": "no_helmet",     # 1 未佩戴
    "person": None,          # 身体框，安全帽检测任务中丢弃
}
CLASS_MAP_WITH_PERSON = {
    "helmet": "helmet",
    "head": "no_helmet",
    "person": "person",
}

VAL_RATIO = 0.10
TEST_RATIO = 0.10
SEED = 42
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def parse_args():
    p = argparse.ArgumentParser("VOC -> YOLO converter for YOLOv8")
    p.add_argument("--img-dir", default=DEFAULT_IMG_DIR, help="图片目录")
    p.add_argument("--xml-dir", default=DEFAULT_XML_DIR, help="XML 标注目录")
    p.add_argument("--out", default=DEFAULT_OUT_DIR, help="输出目录")
    p.add_argument("--val", type=float, default=VAL_RATIO, help="验证集比例")
    p.add_argument("--test", type=float, default=TEST_RATIO, help="测试集比例")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--copy", action="store_true", help="复制图片而不是创建硬链接")
    p.add_argument("--keep-person", action="store_true", help="保留 person 类")
    return p.parse_args()


def build_class_table(keep_person):
    mapping = CLASS_MAP_WITH_PERSON if keep_person else CLASS_MAP
    names = [v for v in mapping.values() if v is not None]
    # 按 names 顺序分配 id，保证 data.yaml 与 txt 中 id 一致
    name2id = {n: i for i, n in enumerate(names)}
    raw2id = {k: (name2id[v] if v is not None else None) for k, v in mapping.items()}
    return raw2id, names


def convert_one(xml_path, img_path, raw2id, img_out, lbl_out):
    """转换单个 XML，返回 (写上/丢弃/越界修正) 的数量统计。"""
    root = ET.parse(xml_path).getroot()

    size = root.find("size")
    if size is not None and size.findtext("width") and size.findtext("height"):
        W, H = int(size.findtext("width")), int(size.findtext("height"))
    else:  # 兜底: 读真实图片尺寸
        from PIL import Image
        W, H = Image.open(img_path).size

    written = dropped_cls = fixed = 0
    lines = []
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip()
        cid = raw2id.get(raw_name, "unknown")
        if cid == "unknown" or cid is None:
            dropped_cls += 1
            continue
        b = obj.find("bndbox")
        if b is None:
            continue
        try:
            x1 = float(b.findtext("xmin")); y1 = float(b.findtext("ymin"))
            x2 = float(b.findtext("xmax")); y2 = float(b.findtext("ymax"))
        except (TypeError, ValueError):
            continue

        # 越界裁剪(标注框超出图像边界时)
        cx1, cy1 = max(0.0, min(x1, x2)), max(0.0, min(y1, y2))
        cx2, cy2 = min(float(W), max(x1, x2)), min(float(H), max(y1, y2))
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            fixed += 1

        bw, bh = cx2 - cx1, cy2 - cy1
        if bw <= 1 or bh <= 1:  # 退化框，丢弃
            continue

        xc = (cx1 + cx2) / 2.0 / W
        yc = (cy1 + cy2) / 2.0 / H
        nw = bw / W
        nh = bh / H
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        written += 1

    # 空标签也生成空 txt —— YOLO 会把它当"背景图"参与训练(负样本)，这是正确的做法
    with open(lbl_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return written, dropped_cls, fixed


def main():
    args = parse_args()
    raw2id, names = build_class_table(args.keep_person)

    # 1. 收集样本
    imgs = {}
    for fn in os.listdir(args.img_dir):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in IMG_EXTS:
            imgs[stem] = os.path.join(args.img_dir, fn)

    samples, miss_xml, miss_img = [], [], []
    for stem, ip in imgs.items():
        xp = os.path.join(args.xml_dir, stem + ".xml")
        if os.path.isfile(xp):
            samples.append((stem, ip, xp))
        else:
            miss_xml.append(stem)
    for fn in os.listdir(args.xml_dir):
        stem = os.path.splitext(fn)[0]
        if stem not in imgs:
            miss_img.append(stem)

    if not samples:
        sys.exit(f"[x] 在 {args.img_dir} / {args.xml_dir} 中没有找到可配对的图片-标注")

    # 2. 划分 train/val/test
    random.seed(args.seed)
    random.shuffle(samples)
    n = len(samples)
    n_test = int(n * args.test)
    n_val = int(n * args.val)
    splits = {
        "test": samples[:n_test],
        "val": samples[n_test:n_test + n_val],
        "train": samples[n_test + n_val:],
    }

    # 3. 建目录
    for sp in splits:
        os.makedirs(os.path.join(args.out, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", sp), exist_ok=True)

    # 4. 转换
    stat = Counter()
    per_class = Counter()
    for sp, items in splits.items():
        for stem, ip, xp in items:
            img_out = os.path.join(args.out, "images", sp, os.path.basename(ip))
            lbl_out = os.path.join(args.out, "labels", sp, stem + ".txt")
            if not os.path.exists(img_out):
                if args.copy:
                    shutil.copy2(ip, img_out)
                else:
                    try:
                        os.link(ip, img_out)          # NTFS 硬链接: 秒级且不占空间
                    except OSError:
                        shutil.copy2(ip, img_out)     # 跨盘/无权限时回退为复制
            w, d, fx = convert_one(xp, ip, raw2id, img_out, lbl_out)
            stat["box_written"] += w
            stat["cls_dropped"] += d
            stat["box_clipped"] += fx
            stat["imgs"] += 1
            if w == 0:
                stat["empty_label"] += 1
            # 统计每类框数
            with open(lbl_out, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        per_class[names[int(line.split()[0])]] += 1

    # 5. 写 data.yaml
    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"# 由 tools/voc2yolo.py 自动生成\n")
        f.write(f"path: {args.out.replace(os.sep, '/')}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n\n")
        f.write(f"nc: {len(names)}\n")
        f.write("names:\n")
        for i, nm in enumerate(names):
            f.write(f"  {i}: {nm}\n")

    # 6. 报告
    print("=" * 62)
    print(f"类别映射 : {raw2id}")
    print(f"类别列表 : {names}  (nc={len(names)})")
    print(f"样本总数 : {n}" + (f"  (缺XML {len(miss_xml)}, 缺图片 {len(miss_img)})"
                             if (miss_xml or miss_img) else ""))
    for sp in ("train", "val", "test"):
        print(f"  {sp:<5}: {len(splits[sp])} 张")
    print(f"写出目标框: {stat['box_written']}  "
          f"丢弃类别框: {stat['cls_dropped']}  "
          f"越界裁剪: {stat['box_clipped']}")
    print(f"空标签图  : {stat['empty_label']} (作为负样本参与训练)")
    print(f"每类框数  : {dict(per_class)}")
    print(f"data.yaml : {yaml_path}")
    print("=" * 62)


if __name__ == "__main__":
    main()
