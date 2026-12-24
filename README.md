# 基于 YOLOv8 的施工现场安全帽佩戴检测系统

数据集：5000 张已标注工地图片（VOC/XML 标注）→ 转换为 YOLO 格式 → 训练 YOLOv8 → 输出可部署权重与实时检测演示。

- 框架：Ultralytics 8.4.218
- 环境：Conda（Python 3.12.12 / torch 2.10.0+cu128 / CUDA 可用）
- 硬件：RTX 4060 Laptop 8GB（训练实测占用 3.6G）

## 快速开始

在项目根目录使用 Python 3.12 执行以下命令。将 `demo.jpg` 换成自己的图片路径。

```bash
python -m pip install -r requirements.txt
python 运行程序.py --source demo.jpg --no-verify
python 启动摄像头.py --source 0
```

仓库附带训练好的 `运行结果/helmet_yolov8s/weights/best.pt`，可直接进行两类检测。区分普通帽子还需安装 `transformers` 并将 `HAT_CLIP_DIR` 指向本地完整的 `openai/clip-vit-base-patch32` 模型目录。缺少该模型时程序会关闭帽型校验。

原始图像、标注、摄像头记录和 ONNX 导出文件未随仓库分发。重新训练时，请自行准备下方目录结构中的 VOC 数据，先运行 `python tools/voc2yolo.py`，再运行 `python train.py`。训练后可用 `--weights runs/helmet_yolov8s/weights/best.pt` 指定新权重。

## 1. 目录结构

```
yolov8-helmet-detection/
├── dataset/                    # 原始数据（勿改）
│   ├── images/                 #   5000 张 .png（416×415 / 416×416）
│   └── annotations/            #   5000 个 VOC .xml
├── tools/
│   ├── voc2yolo.py             # XML -> YOLO txt 转换 + 划分 + 生成 data.yaml
│   ├── check_labels.py         # 标签可视化校验（把 txt 画回图片）
│   ├── evaluate.py             # test 划分评估，输出逐类指标表
│   └── verify_onnx.py          # ONNX 导出校验：精度 / 逐框一致性 / 耗时
├── yolo_dataset/               # 转换产物（训练用）
│   ├── images/{train,val,test} #   4000 / 500 / 500
│   ├── labels/{train,val,test} #   同名 .txt
│   └── data.yaml               #   nc=2, names=[helmet, no_helmet]
├── train.py                    # 训练入口
├── 运行程序.py                  # 推理/演示（图片/文件夹/视频/摄像头 + 违规记录）
├── 启动摄像头.py                # 摄像头实时监测（跟踪去重/抓拍报警/统计看板/录像）
├── hat_verifier.py             # 帽子类型校验：安全帽 vs 普通帽子/裸头（CLIP）
├── models/
│   └── hardhat_ref.npz         #   安全帽原型 + 分类器权重 + 阈值（10KB）
└── runs/                       # 训练与推理输出
```

## 2. 类别映射

原始标注里有三类，做安全帽检测只需两类：

| 原始 XML 标签 | 含义 | 映射为 | YOLO id |
|---|---|---|---|
| `helmet` | 戴了安全帽的头部 | `helmet` | 0 |
| `head` | 未戴安全帽的裸头 | `no_helmet` | 1 |
| `person` | 人体全身框（751 个） | 丢弃 | — |

`person` 是身体框，与头部框大量重叠，混入会干扰"帽子/裸头"的判别，因此默认剔除。
如需三类，执行：`python tools/voc2yolo.py --keep-person`。

## 3. 标签格式（关键）

YOLO 用**归一化中心坐标**，与 VOC 的绝对像素左上/右下坐标不同：

```
VOC :  <xmin>357</xmin> <ymin>116</ymin> <xmax>404</xmax> <ymax>175</ymax>     (像素)
YOLO:  class_id  x_center  y_center  width  height                            (0~1，除以 W/H)
```

转换公式：`xc=(x1+x2)/2/W`，`yc=(y1+y2)/2/H`，`w=(x2-x1)/W`，`h=(y2-y1)/H`。

转换做了三件事：越界框裁剪到图像边界、宽高 ≤1px 的退化框丢弃、空标注写空 txt（作为负样本参与训练）。

## 4. 数据体检与校验结果

| 检查项 | 结果 |
|---|---|
| 图片 / XML 配对 | 5000 / 5000，无缺失 |
| XML 声明尺寸 vs 真实图片尺寸 | 完全一致，0 处不符 |
| 空标注图片 | 0 张 |
| 越界/非法框 | 0 个（1 个 ≤1px 退化框被丢弃） |
| 写出目标框总数 | 24750（helmet 18965 / no_helmet 5785） |
| txt 反算回像素 vs XML 原坐标 | 最大误差 **0.0003 像素**（等价转换） |

## 5. 训练

```bash

# 完整训练（默认 yolov8s / 100 epochs / 640 / batch16）
python train.py

# 参数常用变体
python train.py --model yolov8n.pt --epochs 150 --batch 32   # 更快、精度略低
python train.py --model yolov8m.pt --epochs 120 --batch 8    # 更准、显存吃紧
python train.py --resume                                       # 断点续训
```

产物在 `runs/helmet_yolov8s/`：`weights/best.pt`、`weights/last.pt`、`results.csv`、
`confusion_matrix.png`、`PR_curve.png`、`results.png`（训练曲线）、`val_batch*_pred.jpg`。

测试集评估：

```bash
python tools/evaluate.py --split test --out runs/test_metrics.md   # 指标表 + runs/eval_test/ 图表
```

**关键超参说明**

| 参数 | 值 | 理由 |
|---|---|---|
| imgsz | 640 | 原图 416，放大到 640 提升小目标（远处工人头部）召回 |
| batch | 16 | 实测 3.6G 显存，留足余量；显存不足改 8 |
| mosaic / close_mosaic | 1.0 / 10 | 末 10 轮关闭 Mosaic，让模型适应真实分布 |
| degrees / scale | 5° / 0.5 | 安全帽不会大幅旋转，只做轻微几何增强 |
| hsv_s / hsv_v | 0.7 / 0.4 | 工地光照、逆光、阴影变化剧烈 |
| patience | 30 | 连续 30 轮 mAP 不升则早停 |

**指标预期**（5000 张、2 类、yolov8s 迁移学习）：
mAP50 ≈ 0.85~0.90，mAP50-95 ≈ 0.55~0.62；`helmet` 通常高于 `no_helmet`
（正类样本量约为负类的 3.3 倍，且裸头多为小目标、遮挡重）。

**实测结果**（2026-11-27 完成，共 89 轮，patience=30 早停；最佳权重出现在第 59 轮）

| 评估集 | 类别 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| val（500 张） | helmet | 0.952 | 0.908 | 0.963 | 0.629 |
| val（500 张） | no_helmet | 0.880 | 0.909 | 0.938 | 0.618 |
| val（500 张） | **all** | 0.916 | 0.909 | 0.950 | 0.623 |
| test（500 张，未参与训练/验证） | helmet | 0.940 | 0.929 | 0.966 | 0.641 |
| test（500 张） | no_helmet | 0.910 | 0.909 | 0.937 | 0.618 |
| test（500 张） | **all** | 0.925 | 0.919 | **0.952** | **0.629** |

测试集指标与验证集基本持平（略高 0.006 mAP50-95），说明没有过拟合。
混淆矩阵显示 helmet 与 no_helmet 的互相误判仅 2% / 1%，主要误差来自低置信度框落在背景（推理时 `--conf 0.25~0.35` 即可抑制）。
训练曲线（`results.png`）：train/val loss 同步单调下降、无发散；mAP50 在第 40 轮左右进入平台期，mAP50-95 在第 55~89 轮稳定在 0.61~0.62，末 10 轮关闭 Mosaic 后小幅提升到 0.623。

## 6. 推理与演示

```bash
# 单张图片
python 运行程序.py --source demo.jpg
# 文件夹批量
python 运行程序.py --source yolo_dataset/images/val --conf 0.5
# 视频（保存结果视频）
python 运行程序.py --source site.mp4 --save-video
# 摄像头实时（q 退出）
python 运行程序.py --source 0 --show
# 批量跑并把违规帧写成 CSV 报表（时间/来源/安全帽/非安全帽/未佩戴/状态）
python 运行程序.py --source yolo_dataset/images/test --log violations.csv
```

结果默认存 `runs/predict/`（绿框"安全帽" + 橙框"非安全帽" + 红框"未佩戴" + 左上角统计面板）。

## 7. 摄像头实时监测（启动摄像头.py）

`运行程序.py --source 0` 只是一个裸窗口；`启动摄像头.py` 是面向"现场监控"场景的完整版本：
**跟踪去重 → 连续帧确认 → 帽子类型校验 → 抓拍留证 → 声音报警 → 统计看板 → 录像**。

```bash

python 启动摄像头.py                 # 默认摄像头 0，实时监测（窗口内按 q 退出）
python 启动摄像头.py --list-cameras  # 先看看机器上有几个摄像头、编号是多少
python 启动摄像头.py --source 1 --width 1280 --height 720
python 启动摄像头.py --source "rtsp://USER:PASSWORD@camera.example.com:554/Streaming/Channels/101"   # 网络摄像头
python 启动摄像头.py --source site.mp4    # 用视频文件模拟摄像头（答辩演示很好用）
python 启动摄像头.py --no-window --record # 无界面后台跑并录像
```

**界面元素**

| 元素 | 含义 |
|---|---|
| 绿框 `安全帽` | YOLO 判为戴了东西，且 CLIP 校验确认是硬质安全帽 → 合规 |
| 橙框 `非安全帽` | 戴了，但校验发现是鸭舌帽/毛线帽/草帽 → **同样算违规** |
| 红框 `未佩戴` | 头上没有遮挡 |
| 左上角看板 | FPS、单帧推理耗时、当前画面三类人数、累计人员数、违规数、违规率 |
| 右上角徽标 | `现场正常`（绿）/ `发现非安全帽`（橙）/ `发现未佩戴`（红），同时整屏出现同色报警边框 |
| 快捷键 | `q`/`ESC` 退出 · `s` 截图 · `空格` 暂停 · `r` 重置统计 · `m` 镜像 · `a` 报警开关 |

**关键参数**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--conf` | 0.45 | 置信度阈值，误报多就调到 0.5~0.6，漏检多就降到 0.35 |
| `--confirm` | 5 | 连续 5 帧都判为未佩戴才记账，滤掉单帧抖动误报 |
| `--dedupe` | 5.0 | 同一位置 5 秒内不重复计数（防止人一低头/被遮挡后换了 ID 重复报警），`0` 关闭 |
| `--cooldown` | 1.0 | 两次抓拍的最小间隔，避免一秒存几十张图 |
| `--no-alarm` | — | 关闭蜂鸣报警 |
| `--no-save` | — | 不落盘（纯演示用） |
| `--imgsz` / `--device` | 640 / 0 | 与训练一致；无显卡改 `--device cpu` |
| `--no-verify` | — | 关闭帽子类型校验，退回"戴了/没戴"两分类 |
| `--hat-thresh` | 0.28 | 安全帽校验阈值，调大更宽松（更容易判为安全帽） |

**产物**

```
runs/camera/
├── violations/      违规抓拍图（红框 + 时间水印，可直接当整改证据）
├── snapshots/       手动截图（按 s）
├── records/         录制视频（--record）
├── violations.csv   违规明细：时间 / 来源 / 目标ID / 置信度 / 连续帧 / 截图 / 状态
└── sessions.csv     每次运行的汇总：时长 / 帧数 / 平均FPS / 人员数 / 违规数 / 违规率
```

实测（RTX 4060，1280×720 摄像头，imgsz=640）：单帧推理 **8~12 ms**，端到端 **25~30 FPS**，
摄像头采集与推理在同一线程，画面延迟约 1 帧。界面截图见 `运行结果/camera_demo.jpg`。

**注意**

- 首次运行 Windows 可能弹"允许应用访问摄像头"，选允许，否则打不开设备。
- 摄像头被微信/腾讯会议等占用时会打不开，先关掉占用程序。
- 中文标签用 PIL 渲染（`cv2.putText` 不支持中文），字体自动找 `msyh.ttc`/`simhei.ttf`。
- 人员计数按"跟踪轨迹"算，同一人长时间离开画面再回来会重新计一次；要求严格可把 `--dedupe` 调大。

## 8. 安全帽类型校验：区分"安全帽"和"普通帽子"

**问题**：数据集只有 `helmet / head` 两类，模型学到的其实是"头上有没有东西"。戴鸭舌帽、毛线帽的人
被 YOLO 判成 `helmet`，界面就显示"已佩戴"——但他戴的并不是工地安全帽。

**为什么不能直接加一类重训**：5000 张训练图里**没有任何"其他帽子"的标注**（`head` 类几乎全是裸头），
没有负样本就学不出第三类，硬加一类只会学到噪声。

**做法：YOLO 之后加一级"帽子类型校验"**（`hat_verifier.py`），两个判据都通过才算安全帽：

```
画面 ─ YOLO ─> 头部框 ─ 裁剪 ─> CLIP 图像特征 ─┬─ 判据A：到安全帽原型簇的距离 <= 0.27
                                              └─ 判据B：P(安全帽) >= 0.45
                                                     ↓ 两者都通过
                                                  判为「安全帽」
```

| 判据 | 做法 | 专治什么 |
|---|---|---|
| A 外观离群 | 训练集采 1600 张安全帽裁剪，k-means 聚成 4 个原型（黄/白/红蓝外观差异大）；取到最近原型的余弦距离 | 鸭舌帽/毛线帽/草帽等"外形就不像硬壳帽"的情况 |
| B 监督分类 | CLIP 特征上训练逻辑回归（正样本=helmet 1600 张，负样本=head 1600 张） | YOLO 把"头发"误判成已佩戴（负样本全是裸头） |

**为什么用两个判据**：单用 A 时，裸头和帽子的特征很近（裸头 98.8% 都能通过距离阈值），
真实摄像头里一个裸头曾被判成"安全帽"，这是最不能接受的错误；单用 B 时对帽子的判别又偏弱。
两者取交集后，裸头被 B 卡住、帽子被 A 卡住，互补。

**其他工程细节**

- 参考文件 `models/hardhat_ref.npz`（约 10 KB）存原型、分类器权重和两个阈值，推理只读它，不依赖 sklearn。
- **多帧投票**：摄像头里每个目标保留最近 5 帧判定，过半为安全帽才算合规，抑制单帧跳色。
- **小目标保护**：头部框高度 < 32 px 不做类型判定（远处人头看不清帽子细节，强行判定只会误报）。
- **优雅降级**：本机没有 CLIP 权重 / 参考文件时，自动退回"戴了/没戴"两分类，主流程不受影响。

**实测指标**

| 项目 | 结果 |
|---|---|
| 安全帽通过率（test 300 张裁剪） | **95.3%** |
| 裸头误判率（test 250 张裁剪） | **4.0%** |
| 普通帽子（鸭舌帽/毛线帽 8 个真实检测框） | **8/8 判为非安全帽** |
| 单帧额外耗时 | GPU 约 3~5 ms/头，摄像头整体仍 30 FPS 左右 |

**构建 / 调参**

```bash
python hat_verifier.py --build --n 1600   # 采样 + 训练 + 标定阈值，写 models/hardhat_ref.npz
python hat_verifier.py --eval             # 打印安全帽/裸头/帽子样例的判定情况
python 启动摄像头.py --hat-thresh 0.30     # 距离阈值调大 = 更宽松（更容易判为安全帽）
python 启动摄像头.py --no-verify           # 完全关闭校验
```

**已知局限（报告里建议如实写）**

1. 校验器只作用于 **YOLO 判为 `helmet` 的框**。若 YOLO 已判成 `no_helmet`（多数情况如此），界面显示
   `未佩戴`（红），不会细分"非安全帽"——两者都算违规，统计口径一致。
2. 安全帽通过率 95.3%，仍有约 4.7% 的安全帽（侧后视角、被遮挡、白色便帽）会被判成"非安全帽"。
3. 彻底解决要补"其他帽子"标注、重训三分类模型；本方案是**不重新标注**前提下的折中，
   用 CLIP 的通用视觉先验替代缺失的标注。

## 9. 导出部署

```bash
# 导出 ONNX（fp32，输入 1×3×640×640，输出 1×6×8400）
python -c "from ultralytics import YOLO; YOLO('runs/helmet_yolov8s/weights/best.pt').export(format='onnx', imgsz=640, opset=12, simplify=True)"

# 导出后必须校验：精度、逐框一致性、耗时一次跑完
python tools/verify_onnx.py --split test
```

**实测校验结果**（best.pt → best.onnx，test 划分 500 张）

| 模型 | 设备 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| best.pt | GPU | 0.9249 | 0.9190 | 0.9515 | 0.6293 |
| best.onnx | CPU(ORT) | 0.9253 | 0.9192 | 0.9479 | 0.6141 |

- 逐框一致性：30 张图共 180 个框，IoU≥0.9 匹配 **180/180（100%）**，类别不一致 0，最大坐标偏差 **0.009 px**
- 单图耗时（imgsz=640，含前后处理）：PT+GPU **9.85 ms / 102 FPS**；PT+CPU 122.21 ms / 8 FPS；ONNX+CPU **86.70 ms / 12 FPS**（相对 PT-CPU 提速 1.41×）
- mAP50-95 掉 0.015 属于**评估口径效应**，不是模型退化：该指标在 conf=0.001 下评估全部低分框，亚像素抖动会改变 IoU 0.90~0.95 高阈值下的 TP/FP 归属；判断部署是否对齐应看上面的逐框一致性。

**部署注意**

1. **对齐预处理**：letterbox 到 640×640（保持长宽比、灰边 114）、RGB、/255 归一化，NMS 的 conf/iou 与训练端一致，否则框会整体偏移或漏检。
2. **ONNX 的 GPU 加速**：本机 `onnxruntime` 只有 `CPUExecutionProvider`，所以上表 ONNX 是 CPU 数字。要用 GPU 需装 `onnxruntime-gpu`（CUDA EP），或直接走 TensorRT：`format='engine', half=True`（需本机装 TensorRT），4060 上可再快 5~10 倍。
3. **FP16 权衡**：`export(format='onnx', half=True)` 体积减半、速度更快，但 no_helmet 这类小目标对量化误差更敏感，导完务必用 `verify_onnx.py` 复测。
4. 权重文件体积：best.pt 22.5 MB（fp16 存储）、best.onnx 42.7 MB（fp32 展开）。

## 10. 常见问题

- **mAP 上不去**：先看 `runs/.../results.png` 的 train/val loss 是否发散；再看 `confusion_matrix.png` 是否 helmet 与 no_helmet 互相混淆（两者外观相近，混淆高时可加 `--imgsz 768` 或改用 yolov8m）。
- **漏检远处的工人**：小目标问题，优先提高 imgsz，其次降低推理 `--conf`（0.25~0.35）。
- **训练中断**：`python train.py --resume` 从 `last.pt` 续训。
- **Windows 报 dataloader/共享内存错误**：把 `--workers` 降到 0 或 2。
- **中文路径读图失败**：`cv2.imread` 不支持中文路径，本工程已用 `imdecode/imencode` 规避。
