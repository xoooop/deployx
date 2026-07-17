"""
中间 Tensor Shape 推断

为什么需要:
    1. TRT 构建需要 Optimization Profile（输入尺寸范围）
    2. 推理代码生成需要精确的 buffer 大小
    3. 检测模型中哪些层会产生动态 shape（TRT 不友好）

方法:
    利用 PyTorch 的 forward hook 机制——在每个算子执行后记录其输出 shape。
    不需要 Autograd（torch.no_grad()），不占用额外显存（只存 shape 元组）。

原理图解:

    input [1,3,224,224]
        │
    ┌───▼───────────┐
    │ Conv2d(3,64)  │ ← hook 抓: out.shape = [1,64,112,112]  (64×112×112 = 802,816)
    ├───────────────┤
    │ BatchNorm2d   │ ← hook 抓: out.shape = [1,64,112,112]  (相同)
    ├───────────────┤
    │ ReLU          │ ← hook 抓: out.shape = [1,64,112,112]
    ├───────────────┤
    │ MaxPool2d     │ ← hook 抓: out.shape = [1,64,56,56]    (64×56×56 = 200,704)
    └───┬───────────┘
        │
        ... 继续

    最终拿到一张表: {层名: (输入shape, 输出shape)}
    这张表用于:
      - TRT Optimization Profile 的 min/opt/max shape
      - 内存分配 (每层输出的最大 size)
      - 识别会导致动态 shape 的算子 (View, Reshape, NonZero 等)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict


class ShapeTracer:
    """
    模型 Shape 追踪器

    用法:
        tracer = ShapeTracer(model)
        tracer.trace(example_input)               # 跑一遍 forward，记录每层 shape
        shapes = tracer.get_shapes()              # 获取所有层的 shape 信息
        report = tracer.generate_shape_report()   # 生成 shape 报告
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.hooks = []
        self.shape_table = OrderedDict()  # {layer_name: {'input': [...], 'output': [...]}}
        self.buffer_sizes = OrderedDict()  # {layer_name: max_buffer_bytes}
        self.dynamic_layers = []  # 产生动态 shape 的层

    def trace(self, example_input: Any) -> None:
        """
        用 example_input 跑一次 forward，通过 hook 记录每层的 shape

        参数:
            example_input: 模型输入（Tensor / dict / tuple）
        """
        self._register_hooks()
        self.model.eval()

        with torch.no_grad():
            if isinstance(example_input, torch.Tensor):
                self.model(example_input)
            elif isinstance(example_input, dict):
                # 尝试两种传参方式：
                #   1. model(**dict) — 适用于 forward(a=..., b=...) 风格
                #   2. model(dict)   — 适用于 forward(batch_dict) 风格 (PointPillars)
                try:
                    self.model(**example_input)
                except TypeError:
                    self.model(example_input)
            elif isinstance(example_input, (list, tuple)):
                self.model(*example_input)

        self._remove_hooks()
        self._compute_buffer_sizes()

    def _hook_fn(self, name: str, module: nn.Module, inp, out):
        """Hook 回调 — 在每个 module forward 后调用"""
        # 记录输入 shape
        input_shapes = []
        for i in inp:
            if isinstance(i, torch.Tensor):
                input_shapes.append(tuple(i.shape))

        # 记录输出 shape
        output_shapes = []
        if isinstance(out, torch.Tensor):
            output_shapes.append(tuple(out.shape))
        elif isinstance(out, (list, tuple)):
            for o in out:
                if isinstance(o, torch.Tensor):
                    output_shapes.append(tuple(o.shape))
        elif isinstance(out, dict):
            for k, v in out.items():
                if isinstance(v, torch.Tensor):
                    output_shapes.append(tuple(v.shape))

        self.shape_table[name] = {
            'module_type': type(module).__name__,
            'input_shapes': input_shapes,
            'output_shapes': output_shapes,
        }

        # 检测动态 shape（输出 shape 不是完全由输入决定的）
        # 典型的动态 shape 算子: NonZero, Unique（输出长度取决于数据内容）
        # 此外 View/Reshape 如果有 -1 参数也可能产生不确定的输出
        if _is_dynamic_module(type(module).__name__):
            self.dynamic_layers.append((name, type(module).__name__))

    def _register_hooks(self):
        """注册 forward hook 到每个 module"""
        for name, module in self.model.named_modules():
            # 跳过容器模块（如 Sequential），只有叶子 module 执行计算
            if len(list(module.children())) == 0 and not isinstance(module, nn.Identity):
                hook = module.register_forward_hook(
                    lambda m, inp, out, n=name: self._hook_fn(n, m, inp, out)
                )
                self.hooks.append(hook)

    def _remove_hooks(self):
        """清理 hook"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def _compute_buffer_sizes(self):
        """根据 shape 表计算每层所需的最大显存 buffer"""
        for name, shapes in self.shape_table.items():
            max_bytes = 0
            for s in shapes['output_shapes']:
                # 假设 FP32 (4 bytes)，后续根据实际 dtype 调整
                size = 4  # float32
                for dim in s:
                    size *= dim
                max_bytes = max(max_bytes, size)
            self.buffer_sizes[name] = max_bytes

    def get_shapes(self) -> OrderedDict:
        """返回完整的 shape 表"""
        return self.shape_table

    def get_total_memory(self) -> int:
        """
        估算中间 tensor 的总显存占用

        注意: 这是 peak 估算（假设所有中间 tensor 同时存在）。
              实际推理中，PyTorch 会复用中间 tensor 的内存。
              TRT 会进一步优化内存分配。

        返回: 总字节数
        """
        total = sum(self.buffer_sizes.values())
        return total

    def get_peak_memory(self) -> int:
        """
        估算峰值显存（考虑层的串行执行）

        返回: 峰值字节数
        """
        return max(self.buffer_sizes.values()) if self.buffer_sizes else 0

    def generate_shape_report(self) -> str:
        """生成 Markdown 格式的 shape 报告"""
        report = "# 模型 Shape 报告\n\n"

        report += "| # | 层名 | 类型 | 输入 Shape | 输出 Shape | 输出元素数 |\n"
        report += "|---|------|------|-----------|-----------|-----------|\n"

        for i, (name, shapes) in enumerate(self.shape_table.items(), 1):
            input_str = ' → '.join(str(s) for s in shapes['input_shapes'])
            output_str = ' → '.join(str(s) for s in shapes['output_shapes'])

            # 计算最大输出元素数
            max_elements = 0
            for s in shapes['output_shapes']:
                elems = 1
                for d in s:
                    elems *= d
                max_elements = max(max_elements, elems)

            report += f"| {i} | `{name[:40]}` | {shapes['module_type']} "
            report += f"| `{input_str[:30]}` | `{output_str[:30]}` "
            report += f"| {max_elements:,} |\n"

        # 统计
        total_bytes = self.get_total_memory()
        peak_bytes = self.get_peak_memory()
        report += f"\n## 显存估算\n\n"
        report += f"- 总中间 tensor: **{total_bytes / (1024**2):.1f} MB** (FP32)\n"
        report += f"- 峰值中间 tensor: **{peak_bytes / (1024**2):.1f} MB**\n"

        if self.dynamic_layers:
            report += f"\n## ⚠️ 动态 Shape 层\n\n"
            report += "以下层的输出 shape 不确定，可能影响 TRT 推理：\n\n"
            for name, mtype in self.dynamic_layers:
                report += f"- `{name}` ({mtype})\n"

        return report


# ---- 辅助函数 ----

def _is_dynamic_module(module_type: str) -> bool:
    """判断一个 module 是否会输出动态 shape"""
    dynamic_ops = {
        'NonZero',      # 输出 = 条件成立的元素个数，不确定
        'Unique',       # 输出 = 去重后的元素个数，不确定
        'MaskedSelect', # 输出 = mask 中 True 的个数
        'ScatterND',    # 可能修改 tensor 形状
    }
    return module_type in dynamic_ops


def infer_batch_size(shapes: OrderedDict) -> Optional[int]:
    """
    从 shape 表中推断 batch size
    取第一个输入 tensor 的第 0 维
    """
    for name, info in shapes.items():
        for s in info['input_shapes']:
            if len(s) > 0:
                return s[0]
    return None


def find_bottleneck_layers(shapes: OrderedDict, top_k: int = 10) -> List[Tuple[str, int]]:
    """
    找出计算量/内存占最大的层

    返回: [(层名, 输出元素数), ...] 降序排列
    """
    rankings = []
    for name, info in shapes.items():
        max_elems = 0
        for s in info['output_shapes']:
            elems = 1
            for d in s:
                elems *= d
            max_elems = max(max_elems, elems)
        rankings.append((name, max_elems, info['module_type']))

    rankings.sort(key=lambda x: -x[1])
    return rankings[:top_k]
