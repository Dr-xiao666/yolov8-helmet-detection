# -*- coding: utf-8 -*-
"""
YOLOv8 安全帽检测 —— 训练脚本
==============================
框架: Ultralytics 8.x   环境: conda env "Dr.xiao" (Python 3.12 / torch 2.10 cu128)

用法:
    python train.py                       # 默认 yolov8s，100 epochs
    python train.py --model yolov8n.pt --epochs 150 --batch 32
    python train.py --resume              # 断点续训最近一次
    python train.py --smoke               # 冒烟测试(1 epoch, 小样本)，验证流程是否通

图片尺寸 416x415/416，训练统一 letterbox 到 imgsz=640(利于小目标)，显存不足时改 --imgsz 512 / --batch 8。
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "yolo_dataset", "data.yaml")


def parse_args():
    p = argparse.ArgumentParser("YOLOv8 helmet detection training")
    p.add_argument("--model", default="yolov8s.pt",
                   help="预训练权重: yolov8n/s/m/l/x.pt 或 yolo11n/s/m.pt")
    p.add_argument("--data", default=DATA)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="'0' GPU 0, 'cpu' 用CPU")
    p.add_argument("--workers", type=int, default=4, help="Windows 建议 4，避免共享内存报错")
    p.add_argument("--optimizer", default="auto")
    p.add_argument("--patience", type=int, default=30, help="早停轮数")
    p.add_argument("--name", default="helmet_yolov8s")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="冒烟测试：1 epoch + 缩小输入")
    return p.parse_args()


def main():
    a = parse_args()
    if not os.path.isfile(a.data):
        sys.exit(f"[x] 找不到 {a.data}，请先运行: python tools/voc2yolo.py")

    from ultralytics import YOLO

    if a.resume:
        # 从 runs 下最近一次训练的 last.pt 续训
        import glob
        cands = glob.glob(os.path.join(ROOT, "runs", "**", "weights", "last.pt"), recursive=True)
        if not cands:
            sys.exit("[x] 没有找到可续训的 last.pt")
        ckpt = max(cands, key=os.path.getmtime)
        print(f"[i] 续训权重: {ckpt}")
        model = YOLO(ckpt)
        model.train(resume=True)
        return

    model = YOLO(a.model)
    if a.smoke:
        a.epochs, a.name = 1, "smoke_test"

    results = model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        optimizer=a.optimizer,
        patience=a.patience,
        project=os.path.join(ROOT, "runs"),
        name=a.name,
        exist_ok=False,
        seed=0,
        deterministic=True,
        plots=True,          # 生成 PR曲线/混淆矩阵/训练曲线
        val=True,
        # ---- 数据增强(工地场景: 光照变化大、遮挡多、目标小) ----
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=5.0,         # 轻微旋转(安全帽不随镜头大幅旋转)
        translate=0.1, scale=0.5, shear=0.0,
        fliplr=0.5, flipud=0.0,
        mosaic=1.0, close_mosaic=10,
        mixup=0.0,
        copy_paste=0.0,
    )

    print("\n" + "=" * 60)
    print(f"训练完成，最佳权重: {os.path.join(model.trainer.save_dir, 'weights', 'best.pt')}")
    print(f"结果目录: {model.trainer.save_dir}")
    print("=" * 60)
    try:
        print(f"最佳 mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)'):.4f}   "
              f"mAP50: {results.results_dict.get('metrics/mAP50(B)'):.4f}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
