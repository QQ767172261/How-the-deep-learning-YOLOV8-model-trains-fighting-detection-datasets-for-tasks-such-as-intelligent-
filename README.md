打架斗殴检测数据集的训练及应用

深度学习YOLOV8模型如何训练打架检测数据集 应用于智能安防暴力检测识别
@[toc]
以下文字及代码仅供参考学习。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7f03ead1bf08429ea89ce5ac24ca31f6.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1fadfd2587d849338fd342d7ba9a68d6.png)

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d7767aa6794e492082a68ec5e50ab1a6.png)

---1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9b596065ddf5428f8f0ed7b4f99a8bb9.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e06ad3717ff64116ba1e8dde55540b3e.png)


### **打架斗殴检测数据集（YOLO格式）**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 打架斗殴检测数据集 |
| **总图像数量** | 9,329 张 |
| **图像来源** | 真实拍摄图片、网络图片、场景拍摄、监控视频截图等 |
| **应用场景** | 电梯乘客打架识别、公共场所暴力行为检测、安防监控等 |
| **任务类型** | 暴力行为识别（1类目标检测） |
| **标注格式** | YOLO `.txt` 格式（每张图对应一个标签文件） |
| **标签类别** | `violence`（暴力/打架斗殴） |
| **类别数量** | 1 类（单类别检测） |
| **数据划分** | 已划分为训练集和验证集 |
| **适用模型** | YOLO 系列（YOLOv5、YOLOv8、YOLOv11n 等），可直接调用训练 |

适用于智慧安防、电梯监控、公共场所异常行为识别等任务。



---

### ✅ 数据集概览

| 项目 | 说明 |
|------|------|
| 图像总数 | 9329 张 |
| 标注格式 | YOLO `.txt` 格式（每图对应一个文件） |
| 类别 | `violence`（class_id = 0） |
| 数据来源 | 真实拍摄、网图、场景拍摄、监控视频抽帧 |
| 分辨率 | 多样（建议统一 resize 到 640×640） |
| 已划分 | 训练集 + 验证集（可直接用于 YOLO） |

---

使用 **Ultralytics YOLOv8** 实现对“打架斗殴”行为的 **目标检测级识别**（即定位画面中正在发生暴力行为的人群区域）

---

## ✅ 一、环境搭建（从零开始）

### 1. 检查 CUDA 驱动（GPU 加速）

```bash
nvidia-smi
```
查看是否支持 CUDA（如 11.8 / 12.1）。若无 GPU 可用 CPU，但训练较慢。

---

### 2. 安装 Anaconda

- 下载地址：[https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)
- 安装后打开 **Anaconda Prompt**（Windows）或终端（Mac/Linux）

---

### 3. 创建 Python 虚拟环境

```bash
# 创建环境
conda create -n violence-detect python=3.9

# 激活环境
conda activate violence-detect
```

---

### 4. 安装必要依赖

```bash
# 安装 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics YOLOv8
pip install ultralytics

# 安装 OpenCV 和其他工具
pip install opencv-python matplotlib pillow tqdm
```

✅ 验证安装：
```python
import torch
print(torch.cuda.is_available())  # 应输出 True（有 GPU 时）
```

---

## ✅ 二、数据集结构（YOLO 格式）

确保你的数据组织如下：

```
datasets/
└── violence/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── data.yaml
```

> ✅ 你说“已分类好训练集和验证集”，请将图片放入对应目录。

---

### `data.yaml` 文件内容

```yaml
# datasets/violence/data.yaml
train: ../datasets/violence/images/train
val: ../datasets/violence/images/val

nc: 1
names: ['violence']
```

---

## ✅ 三、训练代码（调用 YOLOv8 官方预训练模型）

### 📌 `train.py`

```python
# train.py
from ultralytics import YOLO
import torch

# 确认设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 加载官方预训练模型（推荐使用 yolov8m 或 yolov8l 提升小目标/复杂场景检测能力）
model = YOLO('yolov8m.pt')  # 可换为 yolov8n, yolov8s, yolov8l 等

# 开始训练
results = model.train(
    data='datasets/violence/data.yaml',   # 指向你的 data.yaml
    epochs=200,                           # 大数据可设 100~300
    imgsz=640,                            # 输入尺寸，可尝试 640 或 1280（若人物小）
    batch=32,                             # 显存足够用 32；不足则 16 或 8
    name='violence_yolov8m',              # 实验名称
    device=device,
    workers=4,                            # 数据加载线程数
    optimizer='AdamW',                    # 更稳定的优化器
    lr0=0.001,                            # 初始学习率
    weight_decay=0.0005,
    patience=30,                          # 早停：30 轮无提升则停止
    project='runs/violence',              # 保存路径
    amp=True,                             # 混合精度训练（加快速度）
    close_mosaic=15,                      # 最后15轮关闭 Mosaic 增强
    # --- 数据增强 ---
    hsv_h=0.015,      # 色调扰动
    hsv_s=0.7,        # 饱和度扰动（监控图可能偏灰）
    hsv_v=0.5,        # 明度扰动（适应暗光环境）
    translate=0.2,
    scale=0.5,
    fliplr=0.5,       # 水平翻转
    mosaic=1.0,       # Mosaic 增强（提升泛化）
    mixup=0.5,        # MixUp 增强（进一步提升鲁棒性）
    degrees=10.0      # 旋转增强
)
```

> 🔍 **建议**：使用 `yolov8m.pt` 或 `yolov8l.pt`，因为打架场景复杂，需要更强的特征提取能力。

---

## ✅ 四、推理代码（检测新图像或视频）

### 📌 `predict.py`

```python
# predict.py
from ultralytics import YOLO

# 加载最佳模型
model = YOLO('runs/violence/violence_yolov8m/weights/best.pt')

# 推理单张图像
results = model.predict(
    source='test_fight.jpg',           # 输入图像路径
    save=True,                         # 保存带框图像
    conf=0.4,                          # 置信度阈值
    iou=0.45,                          # NMS IOU 阈值
    show=False,                        # 不弹窗
    project='runs/predict',            # 保存目录
    name='violence_test'               # 子目录名
)

# 打印结果
for result in results:
    boxes = result.boxes
    print(f"检测到 {len(boxes)} 处暴力行为")
    for box in boxes:
        cls = int(box.cls)
        conf = float(box.conf)
        xyxy = box.xyxy.cpu().numpy()[0]
        print(f"  类别: violence, 置信度: {conf:.3f}, 位置: [{xyxy}]")
```

#### ✅ 视频推理（如监控录像）

```python
# 推理视频
results = model.predict(
    source='surveillance.mp4',
    save=True,
    conf=0.4,
    project='runs/predict_video',
    name='fight_detection'
)
```

---

## ✅ 五、评估模型性能

### 📌 `evaluate.py`

```python
# evaluate.py
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/violence/violence_yolov8m/weights/best.pt')

# 在验证集上评估
metrics = model.val(
    data='datasets/violence/data.yaml',
    split='val',
    imgsz=640,
    batch=32,
    conf=0.001,  # 评估时用低阈值
    iou=0.6,
    device=device,
    project='runs/eval',
    name='violence_val'
)

# 输出关键指标
print(f"✅ mAP@0.5:      {metrics.box.map:.4f}")
print(f"✅ mAP@0.5:0.95: {metrics.box.map50_95:.4f}")
print(f"✅ Precision:    {metrics.box.p:.4f}")
print(f"✅ Recall:       {metrics.box.r:.4f}")
```

> 📌 **重点关注 Recall（召回率）**：避免漏检真实打架事件！

---

## ✅ 六、模型部署建议

### 1. 导出为 ONNX（用于部署到服务器或边缘设备）

```python
# export.py
from ultralytics import YOLO

model = YOLO('runs/violence/violence_yolov8m/weights/best.pt')
model.export(format='onnx', imgsz=640, dynamic=True)
```
生成 `best.onnx`，可用于 OpenCV、TensorRT、ONNX Runtime 推理。

---

### 2. 实时监控报警系统原型（可选）

你可以结合 OpenCV 实现：

```python
# live_detection.py
import cv2
from ultralytics import YOLO

model = YOLO('runs/violence/violence_yolov8m/weights/best.pt')
cap = cv2.VideoCapture(0)  # 或 RTSP 流

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5, verbose=False)
    annotated_frame = results[0].plot()

    # 若检测到 violence，打印警告
    if len(results[0].boxes) > 0:
        cv2.putText(annotated_frame, "ALERT: Violence Detected!", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('Violence Detection', annotated_frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## ✅ 七、总结与优化建议

| 项目 | 建议 |
|------|------|
| 模型选择 | `yolov8m` 或 `yolov8l`（精度优先） |
| 输入尺寸 | `imgsz=640` 或 `1280`（若人物小） |
| 关注指标 | **Recall > 90%**，避免漏报 |
| 部署场景 | 电梯、地铁、校园、夜市等 |
| 数据增强 | 已启用 Mosaic/MixUp/Hue，适应复杂光照 |
| 后续优化 | 收集误检样本进行 **增量训练** |

---

## ✅ 八、完整命令清单

| 步骤 | 命令 |
|------|------|
| 环境 | `conda create -n violence-detect python=3.9` |
| 安装 | `pip install ultralytics torch` |
| 训练 | `python train.py` |
| 推理 | `python predict.py` |
| 评估 | `python evaluate.py` |
| 导出 | `python export.py` |

---


