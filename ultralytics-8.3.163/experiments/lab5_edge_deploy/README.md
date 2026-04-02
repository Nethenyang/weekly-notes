# 实验五：基于边缘算力的轻量化智能视觉系统部署与应用

本目录提供从模型导出到端侧部署的完整最小工程：

1. **Step1** 模型瘦身与静态图导出（PyTorch `.pt` -> ONNX）
2. **Step2** 视觉推理全链路（预处理/推理/后处理解耦）
3. **Step3** 工程验收与基准（640x640 vs 320x320 FPS 与小目标边界指示）

## 目录

- `step1_export_onnx.py`：导出 ONNX
- `onnx_detector.py`：解耦后的检测器核心模块
- `step2_realtime_onnx.py`：实时摄像头/视频推理与 FPS 叠加
- `step3_benchmark.py`：640/320 对比基准并输出 CSV

## 运行顺序

在已激活的 yolo 环境里执行。

### Step 1: 导出 ONNX（推荐 yolov8s）

```bash
python experiments/lab5_edge_deploy/step1_export_onnx.py --weights yolov8s.pt --imgsz 640 --device cpu
```

导出结果默认在：

- `experiments/lab5_edge_deploy/models/yolov8s_640.onnx`

### Step 2: 实时推理

先确定要使用的 ONNX 文件（例如）：

- `experiments/lab5_edge_deploy/models/yolo11s_640.onnx`
- `experiments/lab5_edge_deploy/models/yolo11x_640.onnx`

然后把命令中的 `--onnx` 改成对应路径即可。

```bash
python experiments/lab5_edge_deploy/step2_realtime_onnx.py --onnx experiments/lab5_edge_deploy/models/yolo11x_640.onnx --source 0 --imgsz 640 --provider CPUExecutionProvider
```

无显示器或远程终端调试可用：

```bash
python experiments/lab5_edge_deploy/step2_realtime_onnx.py --onnx experiments/lab5_edge_deploy/models/yolo11x_640.onnx --source 0 --imgsz 640 --provider CPUExecutionProvider --no-view --max-frames 120
```

效果验收（基础及格线）：

- 能稳定打开摄像头
- 能框出目标
- 标签与置信度正常渲染
- 左上角实时显示 FPS

### Step 3: 640/320 基准测试

```bash
python experiments/lab5_edge_deploy/step3_benchmark.py --onnx experiments/lab5_edge_deploy/models/yolo11s_640.onnx --source 0 --frames 180
```

输出：

- 终端打印两组指标
- `experiments/lab5_edge_deploy/benchmark_results.csv`

字段说明：

- `avg_infer_ms`：平均单帧推理耗时
- `avg_fps`：平均帧率
- `avg_det_count`：平均检测数量
- `avg_small_obj_count`：小目标指示值（面积占比 < 1%）

## 工程 Trade-off 结论模板

- 320 通常比 640 获得更高 FPS
- 同时小目标指示值会下降，远距离微小目标更容易漏检
- 这是边缘部署在固定算力约束下的典型速度-精度博弈

## 进一步优化（当强制 FPS > 30 且不降分辨率）

- 多线程异步采集/推理解耦
- ONNX Runtime 图优化开关与 I/O binding
- INT8 量化模型替换
- 改善后处理（向量化/NMS优化）
