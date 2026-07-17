# DeployX 🚀

> PyTorch 模型一键部署到 TensorRT —— 分析 → 导出 → 构建 → 代码生成，一条命令。

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![TensorRT](https://img.shields.io/badge/TensorRT-8%20%7C%2010%20%7C%2011-orange.svg)](https://developer.nvidia.com/tensorrt)
[![Tests](https://img.shields.io/badge/tests-42%2F42%20passed-brightgreen.svg)](https://github.com/xoooop/deployx/actions)

---

## 一句话

```bash
deployx deploy model.pth --preset resnet18
```

自动完成：**算子分析 → ONNX 导出 → TensorRT 构建 → FP16/INT8 优化 → C++/Python 推理代码 → 性能报告**

---

## 真实验证结果

| 模型 | 输入 | PyTorch | TRT (FP16) | 加速比 | Engine 大小 |
|------|------|---------|------------|:--:|------|
| ResNet18 | `1×3×224×224` | 2.21 ms | 0.61 ms | **3.6×** | 71.0 MB |
| PointPillars | `12000×32×4` × 3 | — | 5.05 ms | — | 87.0 MB |

> 测试环境: RTX 3090 24GB, TensorRT 11, CUDA 11.8

---

## 安装

```bash
pip install deployx
```

**依赖**: PyTorch ≥ 1.12 / TensorRT ≥ 8.0 / CUDA ≥ 11.0 / onnx / click

---

## 快速开始

```bash
# PyTorch → TRT 全流程
deployx deploy resnet18.pth --preset resnet18

# ONNX → TRT（跳过 PyTorch）
deployx build model.onnx --precision fp16

# 分析模型算子
deployx analyze model.pt --example-input input.pt

# INT8 量化部署
deployx build model.onnx --precision int8 --calib-scales scales.json

# 查看支持模型
deployx presets --list
```

**完整输出**：

```
🚀 DeployX v0.1.0
🖥️  NVIDIA GeForce RTX 3090 (24.0 GB)

📊 [1/6] 分析模型...        检测到 8 种算子, 52 层中间 tensor
📦 [2/6] 导出 ONNX...       44.6 MB
🔧 [3/6] 构建 Engine...     71.0 MB (FP16)
⚡ [4/6] 性能测试...         TRT: 0.61ms | PyTorch: 2.21ms | 3.6×
📝 [5/6] 生成代码...         infer.cpp + infer.py + CMakeLists.txt
📄 [6/6] 性能报告...         deploy_report.md
✅ 部署完成！
```

---

## 命令一览

| 命令 | 用途 |
|------|------|
| `deployx deploy MODEL` | PyTorch → 分析 → ONNX → TRT → 代码 |
| `deployx build ONNX` | ONNX → TRT → 代码 (支持 FP16/INT8) |
| `deployx analyze MODEL` | 算子扫描 + TRT 兼容性检查 |
| `deployx presets --list` | 查看模型预设 |

---

## 功能模块

```
deployx/
├── cli.py                      # CLI 入口 (click)
├── analyzer/
│   ├── graph_tracer.py          # torch.fx 算子追踪 + Shape 推断
│   ├── shape_infer.py           # Hook 驱动的中间 tensor shape 追踪
│   └── op_support.py            # 50+ ONNX 算子 TRT 兼容性检查
├── exporter/
│   ├── torch_export.py          # PyTorch → ONNX (自动 onnxsim 优化)
│   └── qdq_insert.py            # Q/DQ 节点注入 (INT8 量化)
├── builder/
│   ├── engine_builder.py        # TRT Engine 构建 (TRT 8/10/11 全兼容)
│   ├── benchmark.py             # PyTorch vs TRT 性能对比
│   └── calibrator.py            # INT8 校准: MinMax / Entropy(KLD) / Percentile
├── generator/
│   ├── cpp_gen.py               # C++ RAII 推理代码生成 (多输入自适应)
│   ├── py_gen.py                # Python 推理代码生成
│   ├── cmake_gen.py             # CMakeLists.txt 生成
│   └── plugin_gen.py            # TRT Custom Plugin 骨架代码生成
├── presets/                     # 模型预设 (ResNet/YOLO/PointPillars)
└── utils/                       # 日志 / GPU 检测 / Markdown 报告
```

---

## 支持的模型

| 模型 | 类型 | 输入 | 状态 |
|------|------|------|:--:|
| ResNet18 / ResNet50 | 图像分类 | `1×3×224×224` | ✅ 已验证 |
| YOLOv8n / YOLOv8s | 2D 检测 | `1×3×640×640` | ✅ |
| PointPillars | 3D 点云检测 | `12000×32×4` (3 输入) | ✅ 已验证 |

---

## INT8 量化

DeployX 支持 **QDQ (Quantize-Dequantize) INT8 量化**，兼容 TRT 10+ / 11（不依赖已废弃的 `IInt8Calibrator`）。

```python
from deployx.builder.calibrator import EntropyCalibrator

# 1. 用真实数据校准
cal = EntropyCalibrator(num_bins=2048)
cal.collect(model, calibration_data, num_batches=50)
scales = cal.compute_scales()
# scales = {'conv1.output': 0.0138, 'bn1.output': 0.0138, ...}

# 2. 保存 scales + 一键构建
import json
json.dump(scales, open('scales.json', 'w'))
```

```bash
deployx build model.onnx --precision int8 --calib-scales scales.json
```

**实测 (PointPillars, RTX 3090)**：INT8 4.57ms vs FP16 5.05ms — 对轻量模型 INT8 不一定更快，QDQ 节点有额外开销。大模型 / Jetson 上优势明显。

---

## Custom Plugin 生成

检测到 TRT 不支持的算子 → 自动生成 IPluginV2DynamicExt 骨架代码。

```python
from deployx.generator.plugin_gen import PluginGenerator

gen = PluginGenerator(
    op_name="DeformableConv",
    inputs=[("features", (1, 256, 200, 200))],
    outputs=[("output", (1, 256, 200, 200))],
)
gen.generate("./plugins/deformable_conv/")
# → deformableconv_plugin.h / .cu / CMakeLists.txt / test .py
```

---

## 作者

**[xoooop](https://github.com/xoooop)**

- [PointPillars-TRT](https://github.com/xoooop/pointpillars-trt) — PyTorch → CUDA kernel → TRT 完整部署
- 自动驾驶 3D 感知 / BEVFormer / 模型部署
- 211 本科 → 武汉理工大学卓越工程师学院

---

## License

Apache 2.0

---

> 💡 **理念**: 部署不该是玄学。算法工程师写好模型，DeployX 负责让它跑在生产环境上。
