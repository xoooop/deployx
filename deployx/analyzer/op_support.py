"""
TensorRT 算子支持检查

原理:
    TensorRT 维护了一个"支持的算子列表"。ONNX parser 遇到不认识的算子 → 报错。
    我们在导出 ONNX 之前先检查一遍，提前告诉用户哪些算子不行。

    这个模块维护一个字典：
        ONNX 算子 → TRT 是否支持 → 最低支持版本

    参考: https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md
"""

from __future__ import annotations

# TensorRT 原生支持的 ONNX 算子（TRT 8.6+）
# 格式: 'op_name': min_trt_version_supported
TRT_SUPPORTED_OPS: dict[str, str] = {
    # ---- 基础数学 ----
    'Add': '7.0', 'Sub': '7.0', 'Mul': '7.0', 'Div': '7.0',
    'Pow': '7.0', 'Sqrt': '7.0', 'Exp': '7.0', 'Log': '7.0',
    'Abs': '7.0', 'Neg': '7.0', 'Floor': '7.0', 'Ceil': '7.0',
    'Reciprocal': '7.0',

    # ---- 矩阵运算 ----
    'MatMul': '7.0', 'Gemm': '7.0',

    # ---- 卷积 ----
    'Conv': '7.0', 'ConvTranspose': '7.0',

    # ---- 池化 ----
    'MaxPool': '7.0', 'AveragePool': '7.0', 'GlobalAveragePool': '7.0',

    # ---- 激活 ----
    'Relu': '7.0', 'LeakyRelu': '7.0', 'Sigmoid': '7.0',
    'Tanh': '7.0', 'Softmax': '7.0', 'Softplus': '7.0',
    'Elu': '7.0', 'Selu': '7.0', 'PRelu': '7.0',
    'Gelu': '8.6', 'Silu': '8.6',

    # ---- 归一化 ----
    'BatchNormalization': '7.0', 'InstanceNormalization': '7.0',
    'LayerNormalization': '8.6',

    # ---- 张量操作 ----
    'Concat': '7.0', 'Split': '7.0', 'Slice': '7.0',
    'Transpose': '7.0', 'Reshape': '7.0', 'Flatten': '7.0',
    'Unsqueeze': '7.0', 'Squeeze': '7.0', 'Tile': '7.0',
    'Gather': '7.0', 'Scatter': '7.0', 'ScatterND': '8.0',
    'Expand': '7.0', 'Pad': '7.0',

    # ---- 缩减 ----
    'ReduceSum': '7.0', 'ReduceMean': '7.0',
    'ReduceMax': '7.0', 'ReduceMin': '7.0',

    # ---- 元素级 ----
    'Cast': '7.0', 'Where': '7.0', 'Clip': '7.0',
    'Equal': '7.0', 'Greater': '7.0', 'Less': '7.0',
    'And': '7.0', 'Or': '7.0', 'Not': '7.0',

    # ---- 图像 ----
    'Resize': '7.0', 'Upsample': '7.0',

    # ---- 注意力 ----
    'Softmax': '7.0',
    # 注意: MultiHeadAttention 不是标准 ONNX 算子，通常被分解为 MatMul+Softmax+Scale

    # ---- 量化 ----
    'QuantizeLinear': '8.0', 'DequantizeLinear': '8.0',

    # ---- 自定义/复杂算子（TRT 不支持） ----
    'NonMaxSuppression': 'unsupported',
    'RoiAlign': 'unsupported',
    'DeformableConv': 'unsupported',
    'GridSample': '8.6',  # TRT 8.6+ 部分支持
}


# PyTorch → ONNX 算子名映射
# _trace_operators 输出 PyTorch 类名/函数名，在这张表里转成 ONNX 名再查 TRT 支持
_PYTORCH_TO_ONNX_OP = {
    # 卷积
    'Conv2d': 'Conv', 'Conv1d': 'Conv', 'Conv3d': 'Conv',
    'ConvTranspose2d': 'ConvTranspose',
    # 归一化
    'BatchNorm2d': 'BatchNormalization', 'BatchNorm1d': 'BatchNormalization',
    'LayerNorm': 'LayerNormalization',
    'InstanceNorm2d': 'InstanceNormalization',
    # 激活
    'ReLU': 'Relu', 'LeakyReLU': 'LeakyRelu',
    'Sigmoid': 'Sigmoid', 'Tanh': 'Tanh',
    'Softmax': 'Softmax', 'GELU': 'Gelu', 'SiLU': 'Silu',
    'ELU': 'Elu', 'SELU': 'Selu', 'PReLU': 'PRelu',
    # 池化
    'MaxPool2d': 'MaxPool', 'AvgPool2d': 'AveragePool',
    'AdaptiveAvgPool2d': 'GlobalAveragePool',
    # 线性
    'Linear': 'Gemm',
    # 张量操作
    'Flatten': 'Flatten', 'Reshape': 'Reshape',
    'Transpose': 'Transpose', 'Permute': 'Transpose',
    'Concat': 'Concat', 'Split': 'Split',
    'Unsqueeze': 'Unsqueeze', 'Squeeze': 'Squeeze',
    # 算术 — 同时匹配 torch.add 和 'add'
    'Add': 'Add', 'add': 'Add', 'Mul': 'Mul', 'mul': 'Mul',
    'Sub': 'Sub', 'sub': 'Sub', 'Div': 'Div', 'div': 'Div',
    'MatMul': 'MatMul',
    # 缩减
    'Mean': 'ReduceMean', 'Sum': 'ReduceSum',
    'Max': 'ReduceMax', 'Min': 'ReduceMin',
    # 其他
    'Dropout': None,        # Dropout → 推理时不参与，忽略
    'Identity': None,        # Identity → 无操作，忽略
    'ReLU6': 'Relu',
    'Hardtanh': 'Clip',
    'Softplus': 'Softplus',
    'LogSoftmax': None,
    # flatten 的各种表示
    'flatten': 'Flatten',
}


def check_trt_support(operators: dict[str, int]) -> list[str]:
    """
    检查算子列表中哪些 TRT 不支持

    参数:
        operators: {'Conv2d': 54, 'ReLU': 49, 'DeformableConv': 2, ...}
                   键名可以是 PyTorch 类名或 ONNX 算子名

    返回:
        不被支持的算子名（原始名称）
    """
    unsupported = []
    for op_name in operators:
        # 先尝试 PyTorch → ONNX 映射
        onnx_name = _PYTORCH_TO_ONNX_OP.get(op_name, op_name)

        if onnx_name is None:
            # 被显式忽略的算子（如 Dropout / Identity）
            continue

        if onnx_name not in TRT_SUPPORTED_OPS:
            unsupported.append(op_name)
        elif TRT_SUPPORTED_OPS[onnx_name] == 'unsupported':
            unsupported.append(op_name)

    return unsupported


def get_trt_version_for_op(op_name: str) -> str:
    """查询某个算子需要的最低 TRT 版本"""
    return TRT_SUPPORTED_OPS.get(op_name, 'unknown')


def is_op_supported(op_name: str, trt_version: str = "8.6") -> bool:
    """检查某个算子在指定 TRT 版本下是否支持"""
    if op_name not in TRT_SUPPORTED_OPS:
        return False

    min_ver = TRT_SUPPORTED_OPS[op_name]
    if min_ver == 'unsupported':
        return False

    # 简单版本比较 (semver)
    def parse(v): return tuple(map(int, v.split('.')))
    return parse(min_ver) <= parse(trt_version)
