# 实验五项目汇报PPT内容（边缘部署轻量化智能视觉）

## 第1页：封面

- 题目：基于边缘算力的轻量化智能视觉系统部署与应用
- 副标题：从模型导出到实时推理与性能评估的完整工程实践
- 汇报人：你的姓名
- 日期：2026年3月29日

讲述重点：

- 本次汇报围绕真实可运行的工程，而不是只讲理论。

---

## 第2页：项目背景与目标

- 背景：边缘设备算力受限，要求在有限资源下实现可用视觉检测。
- 目标：

1. 将 YOLO 权重导出为 ONNX，提升跨平台部署能力。
2. 构建预处理-推理-后处理解耦的实时检测链路。
3. 通过 640 与 320 输入尺寸对比，量化速度-精度权衡。

可展示图：

- 边缘设备场景图（摄像头、工控机、终端显示）。

---

## 第3页：YOLO基本理念与发展

- YOLO 全称：You Only Look Once。
- 核心思想：整张图只做一次前向传播，就得到所有检测结果。
- 对比两阶段检测器：YOLO 速度优势明显，更适合实时任务。

版本脉络（你可口头扩展）：

1. YOLOv1-v3：由 Joseph Redmon 团队提出并持续演进。
2. YOLOv6：由美团团队开源，强调工业落地与推理效率。

可讲的小记忆点：

- “You Only Look Once” 可类比为“看一眼就完成定位与分类”。
- 课堂表达可加一句：生命只有一次，大家珍惜；检测也尽量一次前向完成。

---

## 第4页：YOLOv6补充概念（grid）

- grid 含义：把输入图像划分为网格（格子）。
- 每个网格负责预测目标信息（位置、类别、置信度）。
- 工程意义：网格化有助于高效并行预测，适合边缘侧实时推理。

可展示图：

- 一张“图像被划分为网格”的示意图（可手工画或网络素材）。

---

## 第5页：开发环境与源码管理

标题建议：实验环境准备与版本一致性

关键点：

1. Anaconda：用于管理 Python 环境与依赖版本。
2. 创建独立 YOLO 环境：避免和其他项目包冲突。
3. 编辑器：推荐 VS Code，便于调试与脚本管理。
4. 安装 Ultralytics 源码时，注意与实验资产版本一致。

Git 概念（可直接讲）：

- `git clone`：第一次把远程仓库完整拷贝到本地。
- `git pull`：在已有本地仓库基础上拉取更新。

建议强调：

- “代码版本”和“数据/模型资产版本”不一致，常导致兼容性问题。

---

## 第6页：`.pt`模型文件初步认识

- `.pt` 是 PyTorch 常用模型文件扩展名。
- 主要用于保存和加载训练好的模型参数或模型对象。

主要用途：

1. 保存模型：训练后可保存 `state_dict` 或整个模型对象。
2. 加载模型：部署或继续训练时直接加载，无需重训。
3. 模型共享：便于共享预训练模型。

一句话理解：

- `.pt` 像“模型能力的压缩包”，推理与迁移都依赖它。

---

## 第7页：对模型的初步认识（代码展示）

标题建议：任务类型、类别、模型大小

代码片段（可直接贴进PPT）：

```python
from pathlib import Path
from ultralytics import YOLO

model = YOLO("yolo11s.pt")

# 1) 查看任务类型
print("task:", model.task)

# 2) 查看可预测类别（id -> name）
print("names:", model.names)

# 3) 查看模型文件大小（MB）
pt_path = Path("yolo11s.pt")
print("model_size_mb:", round(pt_path.stat().st_size / 1024 / 1024, 2))
```

讲解点：

- `model.task` 常见结果有 `detect`、`segment`、`pose`、`classify`。
- `model.names` 显示该模型能识别的类别名称。
- 大小指标可用于后续比较“精度-速度-存储”三者关系。

---

## 第8页：工程架构总览

- 工程目录核心文件：

1. step1_export_onnx.py：模型导出
2. onnx_detector.py：检测器核心模块
3. step2_realtime_onnx.py：实时推理
4. step3_benchmark.py：性能对比与 CSV 输出

- 流程：

1. PT 模型导出 ONNX
2. 视频流输入
3. 预处理（letterbox + normalize）
4. ONNX Runtime 推理
5. 后处理（解码 + NMS）
6. 可视化与 FPS 统计

可展示图：

- 一张流程图（输入到输出全链路）。

---

## 第9页：Step1 模型导出（代码展示）

标题建议：模型瘦身与静态图导出

代码片段（可直接贴进PPT）：

```python
from ultralytics import YOLO

model = YOLO(str(weights))
exported = model.export(
    format="onnx",
    imgsz=args.imgsz,
    opset=args.opset,
    dynamic=args.dynamic,
    simplify=args.simplify,
    device=args.device,
)
```

讲解点：

- 通过 ONNX 格式完成框架解耦，便于后续使用 ONNX Runtime 部署。
- 当前默认 opset=18，兼顾稳定性与兼容性。
- 导出后统一拷贝到 models 目录，便于管理不同尺寸和模型版本。

可补充命令：

```bash
python experiments/lab5_edge_deploy/step1_export_onnx.py --weights yolov8s.pt --imgsz 640 --device cpu
```

---

## 第10页：Step2 实时推理链路（代码展示）

标题建议：预处理-推理-后处理解耦

代码片段（可直接贴进PPT）：

```python
detector = YOLOOnnxDetector(
    onnx_path=args.onnx,
    imgsz=args.imgsz,
    conf_thres=args.conf,
    iou_thres=args.iou,
    providers=[args.provider],
)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    t0 = time.perf_counter()
    dets = detector.infer(frame)
    dt = time.perf_counter() - t0
```

讲解点：

- 检测器对象负责统一封装推理细节，主循环逻辑保持清晰。
- 单帧耗时用高精度计时器统计，为 FPS 评估提供直接依据。
- 结构上利于后续替换模型、替换硬件后端（CPU/GPU/NPU）。

---

## 第11页：核心后处理逻辑（代码展示）

标题建议：解码与 NMS

代码片段（可直接贴进PPT）：

```python
class_ids = np.argmax(cls_scores, axis=1)
scores = cls_scores[np.arange(len(class_ids)), class_ids]

mask = scores >= self.conf_thres
boxes_xywh = boxes_xywh[mask]

indices = cv2.dnn.NMSBoxes(boxes, scores.tolist(), self.conf_thres, self.iou_thres)
```

讲解点：

- 先取每个候选框的最大类别置信度，再按阈值过滤。
- 使用 NMS 抑制重叠框，减少重复检测。
- 将 letterbox 坐标映射回原图，保证框的位置正确。

---

## 第12页：Step3 基准测试设计（代码展示）

标题建议：640 vs 320 对比评估

代码片段（可直接贴进PPT）：

```python
for imgsz in (640, 320):
    row = run_one_resolution(
        onnx=args.onnx,
        source=source,
        imgsz=imgsz,
        conf=args.conf,
        iou=args.iou,
        provider=args.provider,
        frames=args.frames,
    )
    results.append(row)
```

讲解点：

- 固定模型与数据源，仅改变输入分辨率，控制变量对比。
- 输出 avg_infer_ms、avg_fps、avg_det_count、avg_small_obj_count。
- avg_small_obj_count 作为小目标边界指标，辅助解释精度变化。

---

## 第13页：实验结果展示（请替换为你的真实结果）

标题建议：最终输出展示（现场重点）

放置内容（占位，汇报前替换）：

1. 实时检测界面截图（含 FPS、检测框、标签）
2. 终端输出截图（Step2 或 Step3）
3. benchmark_results.csv 核心数据表

建议表格模板：

| imgsz | avg_infer_ms | avg_fps | avg_det_count | avg_small_obj_count | frames |
| ----- | ------------ | ------- | ------------- | ------------------- | ------ |
| 640   | [填写]       | [填写]  | [填写]        | [填写]              | [填写] |
| 320   | [填写]       | [填写]  | [填写]        | [填写]              | [填写] |

建议配文模板：

- 在本机 CPUExecutionProvider 条件下，320 分辨率获得更高帧率，但小目标指标存在下降。

---

## 第14页：结果分析与Trade-off

- 结论1：320 通常带来更高 FPS，满足实时性更容易。
- 结论2：640 对小目标更友好，漏检风险相对更低。
- 结论3：边缘部署本质是速度与精度在固定算力下的平衡。

分析表达模板：

- FPS 提升倍率：FPS_320 / FPS_640 = [填写] 倍
- 小目标指标差值：Small_640 - Small_320 = [填写]

---

## 第15页：工程价值与可落地性

- 价值1：形成可复现最小部署链路，便于教学和迁移。
- 价值2：模块化设计支持后续扩展（量化、异步、多线程）。
- 价值3：输出 CSV，为后续可视化报表和自动验收提供数据基础。

可展示图：

- 你的目录结构截图 + 一张运行截图。

---

## 第16页：优化方向（下一步工作）

- 多线程异步：采集与推理分离，减少阻塞。
- ONNX Runtime 优化：图优化级别、I/O Binding。
- 量化部署：INT8 替换，进一步提升吞吐。
- 后处理优化：向量化与 NMS 优化，降低 CPU 开销。

建议一句话收束：

- 下一阶段目标是在不显著牺牲检测效果前提下，将端侧 FPS 稳定提升至更高水平。

---

## 第17页：总结与答疑

- 已完成：导出、实时推理、基准评估三步闭环。
- 已补充：YOLO 理念、版本脉络、环境搭建与模型文件认知。
- 已验证：边缘场景下存在明确速度-精度权衡。
- Q&A

可加一句结束语：

- 欢迎老师和同学提出改进建议，我会在后续版本中持续优化。

---

## 附录页（可选）：运行命令速查

```bash
# Step1: 导出 ONNX
python experiments/lab5_edge_deploy/step1_export_onnx.py --weights yolov8s.pt --imgsz 640 --device cpu

# Step2: 实时推理
python experiments/lab5_edge_deploy/step2_realtime_onnx.py --onnx experiments/lab5_edge_deploy/models/yolo11x_640.onnx --source 0 --imgsz 640 --provider CPUExecutionProvider

# Step3: 基准测试
python experiments/lab5_edge_deploy/step3_benchmark.py --onnx experiments/lab5_edge_deploy/models/yolo11s_640.onnx --source 0 --frames 180
```
