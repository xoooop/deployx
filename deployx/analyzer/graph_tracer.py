"""
模型计算图分析器

功能:
    1. 加载 PyTorch 模型
    2. 用 torch.fx / torch.jit 追踪计算图
    3. 统计算子种类和数量
    4. 推断中间 tensor 的 shape
"""

import torch
from typing import Dict, List, Tuple, Optional, Any


def analyze_model(
    model_path: str,
    example_input_path: Optional[str] = None,
    preset: Optional[str] = None,
    preloaded_model: Optional[torch.nn.Module] = None,
    preloaded_input: Optional[Any] = None,
) -> Dict:
    """
    分析 PyTorch 模型

    参数:
        model_path:        模型文件路径（.pt 或 .pth）
        example_input_path: 样例输入文件路径
        preset:             模型预设名称
        preloaded_model:    可选，已经加载好的模型（跳过文件加载）
        preloaded_input:    可选，已经准备好的输入（跳过文件加载）

    返回:
        {
            'param_count': int,
            'input_shape': tuple,
            'output_shape': tuple,
            'operators': {op_name: count},
            'model_type': str,
            'input_dtype': str,
        }
    """
    if preloaded_model is not None:
        model = preloaded_model
        model_type = 'preloaded'
    else:
        model, model_type = _load_model(model_path)

    if preloaded_input is not None:
        example_input = preloaded_input
    else:
        example_input = _load_example_input(example_input_path, preset)

    # 统计参数量
    param_count = sum(p.numel() for p in model.parameters())

    # 用 torch.fx 追踪计算图
    ops = _trace_operators(model, example_input)

    # 推断输入输出 shape
    input_shape, output_shape, input_dtype = _infer_shapes(
        model, example_input
    )

    return {
        'param_count': param_count,
        'input_shape': input_shape,
        'output_shape': output_shape,
        'input_dtype': input_dtype,
        'operators': ops,
        'model_type': model_type,
    }


def _load_model(model_path: str) -> Tuple[torch.nn.Module, str]:
    """加载模型（支持 torchscript 和 state_dict + 预设）"""
    # 方式 1: TorchScript
    try:
        model = torch.jit.load(model_path)
        return model, 'torchscript'
    except Exception:
        pass

    # 方式 2: state_dict — 需要用户在 CLI 指定 --preset
    # 预设会被调用方通过 preloaded_model 传入，这里只保底
    # 如果走不到 preset 路径，就是不知道怎么加载
    raise NotImplementedError(
        "无法自动加载模型。可能原因:\n"
        "  1. 文件不是 TorchScript 格式\n"
        "  2. 是 state_dict 但没有指定 --preset\n"
        "\n"
        "请指定 --preset (resnet18 / resnet50 / yolov8n / pointpillars)\n"
        "或先用 torch.jit.trace() 将模型导出为 TorchScript 格式"
    )


def _load_example_input(path: Optional[str], preset: Optional[str]):
    """加载样例输入"""
    if path:
        data = torch.load(path)
        if isinstance(data, dict):
            return data
        return data  # 裸 tensor

    # 没有输入 → 用预设
    if preset:
        from deployx.presets import get_example_input
        return get_example_input(preset)

    raise ValueError("需要 --example-input 或 --preset 来提供样例输入")


def _trace_operators(model: torch.nn.Module, example_input) -> Dict[str, int]:
    """
    用 torch.fx 追踪算子

    原理: torch.fx 把 PyTorch 模型变成中间表示（类似编译器 IR），
          然后我们可以遍历每个节点，统计算子类型。

          你的模型:
            Conv → BN → ReLU → Conv → BN → ReLU → ...

          fx 追踪后:
            Graph:
              %x : Tensor = placeholder
              %conv1 : Tensor = call_module[conv1](%x)
              %bn1 : Tensor = call_module[bn1](%conv1)
              %relu1 : Tensor = call_function[relu](%bn1)
              ...

          我们做的: 遍历所有节点，按类型计数
    """
    ops = {}

    try:
        # 方式 1: torch.fx.symbolic_trace（对标准 PyTorch 模型最有效）
        from torch.fx import symbolic_trace

        # fx 需要实际数据跑一遍，所以 model 必须能接受 example_input
        if isinstance(example_input, torch.Tensor):
            traced = symbolic_trace(model)
        elif isinstance(example_input, dict):
            # 包装成一个接受 dict 的 forward
            class DictWrapper(torch.nn.Module):
                def forward(self, **kwargs):
                    return model(kwargs)
            traced = symbolic_trace(DictWrapper())
        else:
            traced = symbolic_trace(model)

        for node in traced.graph.nodes:
            if node.op in ('call_function', 'call_module', 'call_method'):
                # 获取算子名字
                if node.op == 'call_module':
                    module = dict(traced.named_modules())[node.target]
                    op_name = type(module).__name__
                elif node.op == 'call_function':
                    raw = str(node.target)
                    # 处理 "<built-in function add>" → "add"
                    #        "torch.flatten"         → "flatten"
                    if 'built-in' in raw or 'method' in raw:
                        # 从 "<built-in function XXX>" 或 "<built-in method XXX...>" 提取名字
                        import re
                        m = re.search(r"function\s+(\w+)", raw)
                        if not m:
                            m = re.search(r"method\s+(\w+)", raw)
                        op_name = m.group(1) if m else raw
                    elif "'" in raw:
                        op_name = raw.split("'")[1]
                    else:
                        # "torch.flatten" → "flatten"
                        op_name = raw.split('.')[-1] if '.' in raw else raw
                else:
                    op_name = node.target

                ops[op_name] = ops.get(op_name, 0) + 1

    except Exception:
        # 方式 2: 手动遍历 named_modules（fallback）
        ops = _fallback_op_count(model)

    return ops


def _fallback_op_count(model: torch.nn.Module) -> Dict[str, int]:
    """Fallback: 不用 fx，直接遍历模型的 module 类型"""
    from collections import Counter
    types = [type(m).__name__ for m in model.modules()]
    return dict(Counter(types))


def _infer_shapes(model, example_input) -> Tuple[tuple, tuple, str]:
    """推断输入输出 shape 和 dtype"""
    model.eval()

    with torch.no_grad():
        if isinstance(example_input, torch.Tensor):
            inp = example_input
            out = model(inp)
        elif isinstance(example_input, dict):
            inp = example_input
            # 尝试两种传参: model(**dict) 和 model(dict)
            # PointPillars 等模型用 forward(self, batch_dict)
            try:
                out = model(**inp)
            except TypeError:
                out = model(inp)
        elif isinstance(example_input, (list, tuple)):
            inp = example_input
            out = model(*inp)
        else:
            raise TypeError(f"不支持的输入类型: {type(example_input)}")

    if isinstance(inp, torch.Tensor):
        input_shape = tuple(inp.shape)
        input_dtype = str(inp.dtype).split('.')[-1]
    else:
        input_shape = "dict / multi-input"
        input_dtype = "varies"

    if isinstance(out, torch.Tensor):
        output_shape = tuple(out.shape)
    elif isinstance(out, dict):
        output_shape = {k: tuple(v.shape) for k, v in out.items()}
    elif isinstance(out, (list, tuple)):
        output_shape = [tuple(o.shape) for o in out]
    else:
        output_shape = str(type(out))

    return input_shape, output_shape, input_dtype


def get_param_count(model: torch.nn.Module) -> int:
    """统计参数量"""
    return sum(p.numel() for p in model.parameters())


def get_flops(model, example_input) -> int:
    """粗略 FLOPs 估算（使用 fvcore，如果装了的话）"""
    try:
        from fvcore.nn import FlopCountAnalysis
        return FlopCountAnalysis(model, example_input).total()
    except ImportError:
        return -1
