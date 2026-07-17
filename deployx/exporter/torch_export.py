"""
ONNX 导出模块

功能:
    1. 封装 torch.onnx.export
    2. 自动处理动态/静态轴
    3. 调用 onnx-simplifier 优化图
    4. 可选: QDQ 节点插入 (INT8 量化)
"""

import torch
import onnx
import os
from typing import Optional


def export_to_onnx(
    model_path: str,
    example_input,
    output_path: str,
    model_info: dict,
    opset_version: int = 14,
    dynamic_batch: bool = False,
    preloaded_model: Optional[torch.nn.Module] = None,
) -> str:
    """
    导出 PyTorch 模型到 ONNX

    参数:
        model_path:    .pth 路径
        example_input: 样例输入 (Tensor 或 tuple)
        output_path:   ONNX 保存路径
        model_info:    analyze_model 返回的模型信息
        opset_version: ONNX opset 版本
        dynamic_batch: 是否启用动态 batch
        preloaded_model: 可选，已经加载好的模型

    返回:
        output_path
    """
    if preloaded_model is not None:
        model = preloaded_model
    else:
        # 加载模型（只支持 TorchScript）
        try:
            model = torch.jit.load(model_path)
        except Exception:
            raise RuntimeError(
                f"无法加载模型: {model_path}\n"
                "如果模型是 state_dict (.pth), 请用 --preset 指定模型类型"
            )

    model.eval()

    # 准备输入
    if isinstance(example_input, torch.Tensor):
        input_tensors = (example_input,)
        input_names = ['input']
    elif isinstance(example_input, (list, tuple)):
        input_tensors = tuple(example_input)
        input_names = [f'input_{i}' for i in range(len(input_tensors))]
    elif isinstance(example_input, dict):
        input_tensors = tuple(example_input.values())
        input_names = list(example_input.keys())
    else:
        raise TypeError(f"不支持的输入类型: {type(example_input)}")

    # 动态轴配置
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {name: {0: 'batch'} for name in input_names}
        # 注意: TRT 某些版本对动态 Squeeze 有问题，生产环境慎用

    # 导出
    torch.onnx.export(
        model,
        input_tensors,
        output_path,
        input_names=input_names,
        output_names=['output'],
        opset_version=opset_version,
        do_constant_folding=True,       # 常量折叠
        dynamic_axes=dynamic_axes,
        export_params=True,
        verbose=False,
    )

    # onnx-simplifier 优化
    try:
        import onnxsim
        model_onnx = onnx.load(output_path)
        model_simp, check = onnxsim.simplify(model_onnx)
        if check:
            onnx.save(model_simp, output_path)
    except ImportError:
        pass  # onnxsim 没装就跳过，不影响
    except Exception:
        pass  # simplify 可能在某些图上失败

    return output_path


def insert_qdq_nodes(onnx_path: str, output_path: str):
    """
    插入 QuantizeLinear → DequantizeLinear 节点（INT8 量化用）

    这是 QDQ 量化模式：
        input → Quantize → Dequantize → Conv → Quantize → Dequantize → ...

    TRT 看到 QDQ 节点 → 自动用 INT8 精度计算
    """
    # 这个功能在 Phase 2 实现
    # 当前可以先手动用 NVIDIA 的 onnx-graphsurgeon 插入 QDQ
    raise NotImplementedError("QDQ 插入功能将在 v0.2 实现")
