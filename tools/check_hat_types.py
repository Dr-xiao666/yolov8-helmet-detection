"""离线复查帽型二次分类，不启动摄像头。使用项目环境运行 python tools/check_hat_types.py。"""
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hat_verifier import HatVerifier, _load, sample_crops


def ordinary_crops():
    # 固定位置便于复现。演示截图带标注，仅用作回归测试。
    samples = {
        "runs/hat_test/beanie_08.jpg": [(60, 30, 235, 215), (295, 0, 475, 230)],
        "runs/hat_test/cap_01.jpg": [(70, 0, 308, 215)],
        "runs/hat_test/cap_02.jpg": [(125, 0, 315, 155)],
        "hat_other_demo.jpg": [(148, 145, 650, 695)],
    }
    crops = []
    for name, boxes in samples.items():
        img = _load(str(ROOT / "运行结果" / name))
        for x, y, right, bottom in boxes:
            crops.append(img[y:bottom, x:right])
    return crops


def compare(hv, name, crops):
    ok, d, p = hv.judge(crops)
    old = (d <= hv.d_thresh) & (p >= hv.p_thresh)
    print(f"{name} 共 {len(crops)} 例，判为安全帽：原规则 {old.sum()}，新规则 {ok.sum()}")


if __name__ == "__main__":
    hv = HatVerifier()
    if not hv.ok or hv.prompts is None:
        raise SystemExit("校验器或帽型文本向量不可用")
    caps = ordinary_crops()
    compare(hv, "普通帽原图裁剪", caps)
    compare(hv, "普通帽尺寸变体（同源，非独立样本）", [
        cv2.resize(c, (side, side), interpolation=cv2.INTER_AREA)
        for c in caps for side in (32, 48, 64, 96, 128, 180, 240)
    ])
    for label, name in enumerate(("安全帽", "未佩戴")):
        compare(hv, name, sample_crops("test", label, 3000, seed=42, min_side=32))
