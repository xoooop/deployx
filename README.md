# DeployX 🚀

> PyTorch 模型一键部署到 TensorRT — `deployx deploy model.pth`

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![TensorRT](https://img.shields.io/badge/TensorRT-8.x%2F10.x-orange.svg)](https://developer.nvidia.com/tensorrt)

---

## 这是什么？

DeployX 帮你把 PyTorch 模型自动转为 TensorRT Engine，并生成可直接集成的 C++/Python 推理代码。

**三件事**：

```
deployx deploy model.pth
```

1. 🔍 **分析模型** — 扫描算子，检查 TRT 兼容性
2. 🔧 **自动部署** — ONNX 导出 → TRT Engine 构建 → 性能测试
3. 📝 **代码生成** — 输出 `infer.cpp` + `CMakeLists.txt` + 性能报告

---

## 安装

```bash
pip install deployx
```

依赖项：
- PyTorch ≥ 1.12
- TensorRT ≥ 8.0
- CUDA ≥ 11.0

---

## 快速开始

```bash
# 一键部署 ResNet
deployx deploy resnet18.pt --preset resnet18

# 或指定精度
deployx deploy model.pt --preset yolov8n --precision fp16

# 分析模型（不部署）
deployx analyze model.pt --example-input input.pt

# 查看支持的预设
deployx presets --list
```

---

## 支持的模型

| 模型 | 类型 | 状态 |
|------|------|:--:|
| ResNet (18/50) | 分类 | ✅ |
| YOLOv8 | 2D 检测 | ✅ |
| PointPillars | 3D 检测 | ✅ |
| EfficientNet | 分类 | 📋 计划 |
| CenterPoint | 3D 检测 | 📋 计划 |
| BEVFormer | BEV 感知 | 📋 计划 |

---

## 项目结构

```
deployx/
├── deployx/
│   ├── cli.py              # CLI 入口
│   ├── analyzer/           # 模型分析 (算子扫描、TRT兼容性检查)
│   ├── exporter/           # ONNX 导出 (torch→onnx→onnxsim)
│   ├── builder/            # TRT 构建 (FP16/INT8 engine)
│   ├── generator/          # 推理代码生成 (C++/Python/CMake)
│   ├── presets/            # 模型预设配置
│   ├── plugins/            # TRT Custom Plugin 库
│   └── utils/              # 日志/报告/GPU信息
├── tests/
├── examples/
├── setup.py
└── README.md
```

---

## 输出示例

```
🚀 DeployX v0.1.0
   模型: resnet18.pt
   精度: fp16
   输出: ./deployx_output/

🖥️  NVIDIA GeForce RTX 3090 (24.0 GB)

📊 [1/6] 分析模型...
   检测到 12 种算子
   ✅ 所有算子 TRT 原生支持

📦 [2/6] 导出 ONNX...
   ✅ ./deployx_output/model.onnx (46.7 MB)

🔧 [3/6] 构建 TensorRT Engine (fp16)...
   ✅ ./deployx_output/engine_fp16.trt (24.1 MB)

⚡ [4/6] 性能基准测试...
   PyTorch:  12.34 ms
   TRT:      3.21 ms
   加速比:   3.8×

📝 [5/6] 生成推理代码...
   ✅ infer.cpp + trt_infer.h
   ✅ infer.py
   ✅ CMakeLists.txt

📄 [6/6] 生成性能报告...
   ✅ deploy_report.md

==================================================
✅ 部署完成！
```

---

## 开源协议

Apache 2.0 — 自由使用、修改、分发。

---

## 作者

**xoooop** — [GitHub](https://github.com/xoooop)

- PointPillars-TRT 作者 — 从 PyTorch 到 CUDA kernel 的完整部署
- BEVFormer 部署优化进行中

---

> 💡 **理念**: 部署不该是玄学。算法工程师写好模型，DeployX 负责让它跑在生产环境上。
