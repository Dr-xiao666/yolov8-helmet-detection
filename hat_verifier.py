# -*- coding: utf-8 -*-
"""
帽子类型校验器（安全帽 vs 普通帽子/裸头）
=========================================
问题：YOLO 只分得出"头上有没有东西"，分不出戴的是不是**工地安全帽**。
      戴鸭舌帽/毛线帽的人被当成 helmet，界面就显示成"已佩戴"。

本模块在 YOLO 后融合外观距离、监督分类和 CLIP 文本相似度。
文本向量由 tools/build_hat_prompts.py 在本地生成，推理只需要一次图像编码。

  判据 A（外观离群）：CLIP 图像特征到"安全帽原型簇"的最小余弦距离 <= D_THRESH
        —— 安全帽是硬壳、单色高饱和、表面光滑，和针织帽/鸭舌帽的外观差得远；
           距离阈值由构建脚本标定。
  判据 B（监督分类）：CLIP 特征上的逻辑回归（正样本=数据集 helmet，
        负样本=数据集 head）给出 P(安全帽) >= P_THRESH
        —— 专治 YOLO 把头发的"裸头"误判成 helmet 的情况（负样本里全是裸头）。

为什么不用"再训一个三分类 YOLO"：数据集 5000 张里没有任何"其他帽子"标注，
head 类几乎全是裸头，没有负样本就学不出第三类。CLIP 是海量图文预训练的通用模型，
它的特征已经"知道"安全帽长什么样，不需要额外标注即可当判据。

构建（只需一次，产物约 10KB）：
  python hat_verifier.py --build      # 采样裁剪图 -> 算原型 + 训练分类器 + 标定阈值
  python hat_verifier.py --eval       # 打印各类样本的判定情况，检查阈值

推理：
  from hat_verifier import HatVerifier
  hv = HatVerifier()
  ok, dist, prob = hv.judge_one(crop_bgr)     # ok=True 表示是安全帽
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
REF_PATH = os.path.join(ROOT, "models", "hardhat_ref.npz")

# 阈值（构建时会用 val 集自动标定并写入 npz，这里是兜底默认值）
DEFAULT_D_THRESH = 0.28     # 判据 A：距离阈值
DEFAULT_P_THRESH = 0.45     # 判据 B：P(安全帽) 阈值
N_PROTO = 4                 # 安全帽原型个数

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def find_clip_dir():
    """找本地 CLIP 权重（transformers 缓存），找不到返回 None"""
    env = os.environ.get("HAT_CLIP_DIR")
    if env and os.path.isdir(env):
        return env
    hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    for pat in ("models--openai--clip-vit-base-patch32", "models--*--clip-vit-base-patch32"):
        for d in glob.glob(os.path.join(hub, pat, "snapshots", "*")):
            if os.path.isfile(os.path.join(d, "pytorch_model.bin")) and \
               os.path.isfile(os.path.join(d, "config.json")):
                return d
    return None


# --------------------------------------------------------------------------- #
# 运行时校验器
# --------------------------------------------------------------------------- #
class HatVerifier:
    def __init__(self, ref_path=REF_PATH, device=None, thresh=None, p_thresh=None, verbose=True):
        self.ok = False
        self.d_thresh = DEFAULT_D_THRESH
        self.p_thresh = DEFAULT_P_THRESH
        self.protos = None
        self.clf = None           # (mu, sd, w, b) 逻辑回归参数，避免运行时依赖 sklearn
        self._model = None
        self._tf = None
        self._torch = None
        self.device = None
        self.prompts = None
        self.auto_thresholds = thresh is None and p_thresh is None
        prompt_path = os.path.join(os.path.dirname(ref_path), "hat_prompts.npz")
        if os.path.isfile(prompt_path):
            with np.load(prompt_path) as bank:
                self.prompts = bank["vectors"].astype(np.float32)
        elif verbose:
            print("[!] 缺少 hat_prompts.npz，使用原双判据。可运行 tools/build_hat_prompts.py 重建")

        if not os.path.isfile(ref_path):
            if verbose:
                print(f"[!] 缺少参考文件 {ref_path}，先运行: python hat_verifier.py --build")
            return
        data = np.load(ref_path)
        self.protos = data["protos"].astype(np.float32)
        self.d_thresh = float(thresh) if thresh is not None else float(data["d_thresh"])
        self.p_thresh = float(p_thresh) if p_thresh is not None else float(data["p_thresh"])
        if "clf_mu" in data.files:
            self.clf = (data["clf_mu"].astype(np.float32), data["clf_sd"].astype(np.float32),
                        data["clf_w"].astype(np.float32), float(data["clf_b"]))

        clip_dir = find_clip_dir()
        if clip_dir is None:
            if verbose:
                print("[!] 没找到本地 CLIP 权重（~/.cache/huggingface），帽子校验已关闭")
            return
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        try:
            import torch
            from transformers import CLIPModel
            from torchvision import transforms
        except Exception as e:
            if verbose:
                print(f"[!] CLIP 依赖不可用（{e}），帽子校验已关闭")
            return

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = CLIPModel.from_pretrained(clip_dir, local_files_only=True,
                                                use_kernels=False).eval().to(self.device)
        self._tf = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ])
        self.ok = True
        if verbose:
            print(f"[i] 帽子校验器就绪: CLIP ViT-B/32 @ {self.device}  "
                  f"距离阈值 {self.d_thresh:.2f}  概率阈值 {self.p_thresh:.2f}  "
                  f"帽型语义校验={'开' if self.prompts is not None else '关'}")

    # ------------------------------------------------------------------ #
    def embed(self, crops_bgr):
        from PIL import Image
        torch = self._torch
        feats = []
        with torch.no_grad():
            for i in range(0, len(crops_bgr), 8):
                batch = [self._tf(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                         for c in crops_bgr[i:i + 8]]
                x = torch.stack(batch).to(self.device)
                o = self._model.vision_model(pixel_values=x)
                f = self._model.visual_projection(o.pooler_output)
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.float().cpu().numpy())
        return np.concatenate(feats, axis=0)

    def distance(self, crops_bgr):
        """判据 A：到最近安全帽原型的余弦距离"""
        if not self.ok or len(crops_bgr) == 0:
            return np.array([], dtype=np.float32)
        return (1.0 - self.embed(crops_bgr) @ self.protos.T).min(axis=1)

    def proba(self, F):
        """判据 B：P(安全帽)"""
        if self.clf is None:
            return np.ones(len(F), dtype=np.float32)
        mu, sd, w, b = self.clf
        z = ((F - mu) / sd) @ w + b
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    def judge(self, crops_bgr):
        """返回融合判断、原型距离和原分类器概率。"""
        if not self.ok or len(crops_bgr) == 0:
            n = len(crops_bgr)
            return np.ones(n, bool), np.zeros(n, np.float32), np.ones(n, np.float32)
        return self.classify_features(self.embed(crops_bgr))

    def judge_states(self, crops_bgr):
        """对 YOLO 的疑似安全帽框区分硬帽、普通帽和裸头，复用一次图像编码。"""
        features = self.embed(crops_bgr)
        ok, distance, probability = self.classify_features(features)
        states = np.where(ok, "helmet", "other_hat")
        if self.prompts is not None:
            scores = features @ self.prompts.T
            bare = scores[:, -1]
            hard = scores[:, :2].max(axis=1)
            other = scores[:, 2:-1].max(axis=1)
            # 裸头需要同时领先硬帽和普通帽，避免仅凭硬帽低分猜测。
            is_bare = (bare - hard > .025) & (bare - other > .015)
            states = states.astype("<U12")
            states[is_bare & (~ok | (probability < .7))] = "no_helmet"
        return states, distance, probability

    def classify_features(self, F):
        d = (1.0 - F @ self.protos.T).min(axis=1)
        p = self.proba(F)
        ok = (d <= self.d_thresh) & (p >= self.p_thresh)
        if self.prompts is not None:
            # 文本原型顺序同 build_hat_prompts.py。使用相对差值，不把相似度当概率。
            scores = F @ self.prompts.T
            hard = scores[:, :2].max(axis=1)
            other = scores[:, 2:-1].max(axis=1)
            bare = scores[:, -1]
            # 普通帽明确领先时否决。模糊小目标的微弱文本差异不覆盖原判断。
            margin = other - hard
            strong_other = (margin > .055) | ((d > .15) & (margin > .03))
            ok &= ~(strong_other & (other > bare))
            if self.auto_thresholds:
                # 两项证据都支持硬帽时，允许另一项略低于默认阈值。
                clear = hard - np.maximum(other, bare) > .015
                borderline = ((d <= self.d_thresh) & (p >= .25)) | (
                    (d <= self.d_thresh + .035) & (p >= .90))
                ok |= clear & borderline
        return ok, d, p

    def judge_one(self, crop_bgr):
        ok, d, p = self.judge([crop_bgr])
        if len(ok) == 0:
            return True, 0.0, 1.0
        return bool(ok[0]), float(d[0]), float(p[0])

    def check_batch(self, crops_bgr):
        """兼容旧接口：只返回距离"""
        return self.distance(crops_bgr)


# --------------------------------------------------------------------------- #
# 数据采样
# --------------------------------------------------------------------------- #
def _load(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def sample_crops(split, cls_id, n, seed=0, min_side=16):
    """从 yolo_dataset 采样指定类别的裁剪图（0=helmet, 1=head）"""
    rng = np.random.default_rng(seed)
    labs = sorted(glob.glob(os.path.join(ROOT, "yolo_dataset", "labels", split, "*.txt")))
    rng.shuffle(labs)
    out = []
    for lp in labs:
        ip = os.path.join(ROOT, "yolo_dataset", "images", split,
                          os.path.splitext(os.path.basename(lp))[0] + ".png")
        if not os.path.isfile(ip):
            continue
        img = _load(ip)
        if img is None:
            continue
        H, W = img.shape[:2]
        for line in open(lp).read().strip().splitlines():
            r = line.split()
            if len(r) < 5 or int(r[0]) != cls_id:
                continue
            xc, yc, w, h = map(float, r[1:5])
            x1, y1 = int((xc - w / 2) * W), int((yc - h / 2) * H)
            x2, y2 = int((xc + w / 2) * W), int((yc + h / 2) * H)
            px, py = int(w * W * 0.15), int(h * H * 0.15)
            x1, y1 = max(0, x1 - px), max(0, y1 - py)
            x2, y2 = min(W, x2 + px), min(H, y2 + py)
            if x2 - x1 < min_side or y2 - y1 < min_side:
                continue
            out.append(img[y1:y2, x1:x2])
        if len(out) >= n:
            break
    return out[:n]


_proto_model = None
_proto_tf = None
_proto_dev = None


def _init_clip_backbone():
    global _proto_model, _proto_tf, _proto_dev
    if _proto_model is not None:
        return
    clip_dir = find_clip_dir()
    if clip_dir is None:
        raise SystemExit("[x] 没找到本地 CLIP 权重（~/.cache/huggingface/hub）")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import CLIPModel
    from torchvision import transforms
    _proto_dev = "cuda" if torch.cuda.is_available() else "cpu"
    _proto_model = CLIPModel.from_pretrained(clip_dir, local_files_only=True,
                                             use_kernels=False).eval().to(_proto_dev)
    _proto_tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def embed_crops(crops, verbose=False, tag=""):
    _init_clip_backbone()
    import torch
    from PIL import Image
    feats = []
    with torch.no_grad():
        for i in range(0, len(crops), 32):
            xs = torch.stack([_proto_tf(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                              for c in crops[i:i + 32]]).to(_proto_dev)
            o = _proto_model.vision_model(pixel_values=xs)
            f = _proto_model.visual_projection(o.pooler_output)
            f = f / f.norm(dim=-1, keepdim=True)
            feats.append(f.float().cpu().numpy())
            if verbose and (i // 32) % 8 == 0:
                print(f"    {tag} {min(i + 32, len(crops))}/{len(crops)}", end="\r")
    return np.concatenate(feats, 0)


# --------------------------------------------------------------------------- #
# 构建参考文件
# --------------------------------------------------------------------------- #
def build_ref(n_pos=1600, n_neg=1600, verbose=True):
    if verbose:
        print(f"[i] 采样安全帽 {n_pos} 张 / 裸头 {n_neg} 张 ...")
    pos_crops = sample_crops("train", 0, n_pos, seed=1)
    neg_crops = sample_crops("train", 1, n_neg, seed=2)
    if verbose:
        print(f"[i] 实际: 安全帽 {len(pos_crops)}，裸头 {len(neg_crops)}，提取 CLIP 特征 ...")
    Fp = embed_crops(pos_crops, verbose, "正样本")
    Fn = embed_crops(neg_crops, verbose, "负样本")
    if verbose:
        print()

    # ---- 判据 A：多原型（安全帽黄/白/红蓝等外观差异大，k 均值分簇后取最近） ----
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=N_PROTO, n_init=6, random_state=0).fit(Fp)
    P = km.cluster_centers_.astype(np.float32)
    P = P / np.linalg.norm(P, axis=1, keepdims=True)

    # ---- 判据 B：CLIP 特征上的逻辑回归 ----
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([Fp, Fn])
    y = np.r_[np.ones(len(Fp)), np.zeros(len(Fn))]
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(X), y)
    mu, sd = sc.mean_.astype(np.float32), sc.scale_.astype(np.float32)
    w = lr.coef_[0].astype(np.float32)
    b = float(lr.intercept_[0])

    def proba(F):
        return 1.0 / (1.0 + np.exp(-(((F - mu) / sd) @ w + b)))

    # ---- 用 val 集（训练没见过的图）标定阈值 ----
    if verbose:
        print("[i] 用 val 集标定阈值 ...")
    vpos = embed_crops(sample_crops("val", 0, 500, seed=7), verbose, "val帽")
    vneg = embed_crops(sample_crops("val", 1, 500, seed=8), verbose, "val头")
    d_pos = (1 - vpos @ P.T).min(1)
    p_pos = proba(vpos)
    d_neg = (1 - vneg @ P.T).min(1)
    p_neg = proba(vneg)

    d_thresh = round(min(0.32, float(np.percentile(d_pos, 99.5)) * 1.1 + 0.01), 3)
    # 概率阈值固定 0.5：实测 val 上 安全帽通过 95.2% / 裸头误判 3.2%，再往上调安全帽掉得很快
    p_thresh = DEFAULT_P_THRESH
    pass_pos = float(np.mean((d_pos <= d_thresh) & (p_pos >= p_thresh)))
    pass_neg = float(np.mean((d_neg <= d_thresh) & (p_neg >= p_thresh)))

    os.makedirs(os.path.dirname(REF_PATH), exist_ok=True)
    np.savez(REF_PATH,
             protos=P, d_thresh=np.float32(d_thresh), p_thresh=np.float32(p_thresh),
             clf_mu=mu, clf_sd=sd, clf_w=w, clf_b=np.float32(b),
             stats=json.dumps({
                 "n_pos": len(pos_crops), "n_neg": len(neg_crops),
                 "d_pos_p50": float(np.percentile(d_pos, 50)),
                 "d_pos_p99": float(np.percentile(d_pos, 99)),
                 "d_pos_max": float(d_pos.max()),
                 "d_neg_p50": float(np.percentile(d_neg, 50)),
                 "p_pos_mean": float(p_pos.mean()),
                 "p_neg_mean": float(p_neg.mean()),
                 "d_thresh": d_thresh, "p_thresh": p_thresh,
             }, ensure_ascii=False))
    if verbose:
        print(f"[i] 判据A 距离: 安全帽 p50={np.percentile(d_pos,50):.3f} "
              f"p99={np.percentile(d_pos,99):.3f} max={d_pos.max():.3f} | 裸头 p50={np.percentile(d_neg,50):.3f}")
        print(f"[i] 判据B 概率: 安全帽均值={p_pos.mean():.3f} | 裸头均值={p_neg.mean():.3f}")
        print(f"[i] 阈值: 距离<={d_thresh}  概率>={p_thresh}")
        print(f"[i] 安全帽通过率={pass_pos*100:.1f}%   裸头误判率={pass_neg*100:.1f}%")
        print(f"[i] 已保存 -> {REF_PATH}")


def eval_ref():
    hv = HatVerifier()
    if not hv.ok:
        return
    print("统计:", json.loads(str(np.load(REF_PATH)["stats"])))
    pos = sample_crops("test", 0, 300, seed=11)
    neg = sample_crops("test", 1, 250, seed=12)
    ok, d, p = hv.judge(pos)
    print(f"  安全帽(test 300): 通过 {ok.mean()*100:.1f}%  距离 p50={np.median(d):.3f}  P均值={p.mean():.3f}")
    ok2, d2, p2 = hv.judge(neg)
    print(f"  裸头  (test 250): 误判为安全帽 {ok2.mean()*100:.1f}%  距离 p50={np.median(d2):.3f}  P均值={p2.mean():.3f}")

    def cap_test():
        from ultralytics import YOLO
        w = os.path.join(ROOT, "运行结果", "helmet_yolov8s", "weights", "best.pt")
        if not os.path.isfile(w):
            return
        y = YOLO(w)
        files = [p for p in sorted(glob.glob(os.path.join(ROOT, "运行结果", "runs", "hat_test", "*.jpg")))
                 if os.path.getsize(p) > 10000 and "montage" not in p]
        files += [p for p in sorted(glob.glob(os.path.join(ROOT, "searched-images", "*.jpg")))
                  if os.path.getsize(p) > 10000]
        for path in files:
            img = _load(path)
            if img is None:
                continue
            H, W = img.shape[:2]
            r = y.predict(img, imgsz=640, conf=0.3, verbose=False)[0]
            crops = []
            for b in r.boxes:
                if y.names[int(b.cls[0])] != "helmet":
                    continue
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                if x2 - x1 < 14 or y2 - y1 < 14:
                    continue
                px, py = int((x2 - x1) * .15), int((y2 - y1) * .15)
                crops.append(img[max(0, y1 - py):min(H, y2 + py), max(0, x1 - px):min(W, x2 + px)])
            if not crops:
                continue
            ok3, d3, p3 = hv.judge(crops)
            tags = ["安全帽" if o else "非安全帽" for o in ok3]
            print(f"  {os.path.basename(path)[:36]:38s} {len(crops)}框 "
                  f"d={np.round(d3,2)} P={np.round(p3,2)} -> {tags}")
    cap_test()


if __name__ == "__main__":
    ap = argparse.ArgumentParser("hat verifier")
    ap.add_argument("--build", action="store_true", help="构建原型 + 分类器 + 阈值")
    ap.add_argument("--eval", action="store_true", help="打印判定情况")
    ap.add_argument("--n", type=int, default=1600, help="每类采样数量")
    ap.add_argument("--thresh", type=float, default=None, help="手动指定距离阈值")
    ap.add_argument("--p-thresh", type=float, default=None, help="手动指定概率阈值")
    a = ap.parse_args()
    if a.build:
        build_ref(n_pos=a.n, n_neg=a.n)
    elif a.eval:
        eval_ref()
    else:
        hv = HatVerifier()
        print("可用" if hv.ok else "不可用")
