"""
QDQ 节点插入 — ONNX INT8 量化

在 ONNX 计算图中插入 QuantizeLinear / DequantizeLinear 节点对：
    input → Q → DQ → Conv → Q → DQ → next_op → ...

TRT 看到 QDQ 对 → 自动用 INT8 计算核心（Tensor Cores INT8）
这是 TRT 10+/11 推荐的做法（因为 IInt8Calibrator 不再暴露）。

工作流:
    1. calibrator.collect() → 收集每层激活值统计信息
    2. calibrator.compute_scales() → 计算每层的量化 scale
    3. insert_qdq() → 将 scale 写入 ONNX 图的 QDQ 节点
    4. TRT builder → 看到 QDQ 对，自动切换 INT8 精度
"""

import numpy as np
from typing import Dict, Optional, List
import os


# 需要插入 QDQ 的算子类型（可被 INT8 量化）
# 先量化 Conv/Gemm/MatMul，逐元素操作（Add/Mul）暂缓
# ——TRT 对这些 op 的 QDQ 解析有额外的 axis 约束
QUANTIZABLE_OPS = {
    'Conv', 'Gemm', 'MatMul',
    'ConvTranspose',
}


def insert_qdq(
    onnx_path: str,
    output_path: str,
    scales: Dict[str, float],
    op_types: Optional[set] = None,
) -> str:
    """
    向 ONNX 图中插入 QDQ 节点

    参数:
        onnx_path:   源 ONNX 模型
        output_path: 输出 ONNX 路径
        scales:      每层的量化 scale (来自 calibrator.compute_scales())
        op_types:    要量化的算子类型。默认: Conv, Gemm, MatMul, Add, Mul

    返回:
        output_path

    注意:
        当前实现使用 onnx.helper 手动构建 QDQ 节点。
        如果安装了 onnx-graphsurgeon，可以使用更简洁的实现。
    """
    import onnx
    from onnx import helper, numpy_helper

    if op_types is None:
        op_types = QUANTIZABLE_OPS

    model = onnx.load(onnx_path)
    graph = model.graph

    # 为每个节点创建一对 Q/DQ 节点
    new_nodes = []
    new_initializers = []

    # 保持 scale tensor 计数的集合，避免重复创建
    scale_tensors: Dict[float, str] = {}

    for node in graph.node:
        # 先插入输入端的 Q→DQ 对
        if node.op_type in op_types:
            for i, input_name in enumerate(node.input):
                # 跳过权重/bias 等已经标注为 initializer 的输入
                # （权重量化用不同的策略，这里只量化激活值）
                if _is_initializer(input_name, graph):
                    continue

                # 查找对应层的 scale
                scale_val = _find_scale_for_input(
                    input_name, scales, node.name, i
                )
                if scale_val is None or scale_val < 1e-10:
                    continue

                # 创建 Q→DQ 节点对
                q_name = f"{node.name}_Q_{i}"
                dq_name = f"{node.name}_DQ_{i}"
                q_output = f"{q_name}_out"
                dq_output = f"{dq_name}_out"

                # Scale tensor (每个 scale 值只创建一次)
                scale_tensor_name = _get_scale_tensor(
                    scale_val, scale_tensors, graph, new_initializers
                )

                # Zero point tensor (对称量化 → zp=0)
                zp_tensor_name = _zero_point_tensor(graph, new_initializers, scale_val)

                # QuantizeLinear: input → INT8
                q_node = helper.make_node(
                    'QuantizeLinear',
                    inputs=[input_name, scale_tensor_name, zp_tensor_name],
                    outputs=[q_output],
                    name=q_name,
                )
                new_nodes.append(q_node)

                # DequantizeLinear: INT8 → FP32
                dq_node = helper.make_node(
                    'DequantizeLinear',
                    inputs=[q_output, scale_tensor_name, zp_tensor_name],
                    outputs=[dq_output],
                    name=dq_name,
                )
                new_nodes.append(dq_node)

                # 替换原节点的输入
                node.input[i] = dq_output

        # 保留原节点
        new_nodes.append(node)

    # 重建图
    new_graph = helper.make_graph(
        nodes=new_nodes,
        name=graph.name,
        inputs=graph.input,
        outputs=graph.output,
        initializer=list(graph.initializer) + new_initializers,
    )

    new_model = helper.make_model(new_graph, opset_imports=model.opset_import)
    new_model.ir_version = model.ir_version

    onnx.save(new_model, output_path)
    return output_path


def _is_initializer(name: str, graph) -> bool:
    """检查一个输入名是否是图的 initializer（权重/bias）"""
    for init in graph.initializer:
        if init.name == name:
            return True
    return False


def _find_scale_for_input(
    input_name: str, scales: Dict[str, float],
    node_name: str, input_idx: int,
) -> Optional[float]:
    """
    为指定输入查找量化 scale

    匹配策略:
        1. 精确匹配输入名
        2. 按层名匹配 (e.g. "conv1.output" 匹配 "conv1" 的输出流向)
        3. 取全局平均 scale 作为 fallback
    """
    # 精确匹配
    if input_name in scales:
        return scales[input_name]

    # 模糊匹配：尝试用 node 名匹配
    for key, scale in scales.items():
        if key.startswith(node_name):
            return scale
        if input_name in key:
            return scale

    # Fallback: 全局平均
    if scales:
        return float(np.mean(list(scales.values())))

    return None


def _get_scale_tensor(
    scale_val: float,
    scale_tensors: Dict[float, str],
    graph,
    new_initializers: List,
) -> str:
    """获取或创建 scale tensor（标量，per-tensor 量化）"""
    from onnx import numpy_helper

    # 量化到 6 位小数避免创建太多重复 tensor
    key = round(scale_val, 6)
    if key in scale_tensors:
        return scale_tensors[key]

    # ⚠️ per-tensor 量化：scale 必须是 0D 标量，不是 1D array
    scale_arr = np.array(scale_val, dtype=np.float32)  # scalar, not [val]
    scale_tensor = numpy_helper.from_array(scale_arr)

    tensor_name = f"scale_{len(scale_tensors)}"
    scale_tensor.name = tensor_name
    new_initializers.append(scale_tensor)

    scale_tensors[key] = tensor_name
    return tensor_name


def _zero_point_tensor(graph, new_initializers: List, scale_val: float) -> str:
    """创建 zero point tensor（对称量化 → ZP=0，标量）"""
    from onnx import numpy_helper

    # 检查是否已经创建了 zp tensor
    zp_name = "zp_int8"
    for init in graph.initializer:
        if init.name == zp_name:
            return zp_name
    for init in new_initializers:
        if init.name == zp_name:
            return zp_name

    # ⚠️ per-tensor 量化：zp 必须是 0D 标量（0 维，不是 [0]）
    zp_arr = np.array(0, dtype=np.int8)   # scalar 0
    zp_tensor = numpy_helper.from_array(zp_arr)
    zp_tensor.name = zp_name
    new_initializers.append(zp_tensor)

    return zp_name


def quantize_onnx_model(
    onnx_path: str,
    output_path: str,
    calibrator,
    model: 'torch.nn.Module',
    calibration_data,
    num_batches: int = 100,
    op_types: Optional[set] = None,
) -> str:
    """
    一键量化: 校准 + QDQ 插入

    参数:
        onnx_path:          源 ONNX
        output_path:        量化后 ONNX
        calibrator:         校准器实例 (MinMaxCalibrator / EntropyCalibrator / etc.)
        model:              PyTorch 模型 (用于跑校准数据)
        calibration_data:   校准数据集迭代器
        num_batches:        校准批次数
        op_types:           要量化的算子类型

    返回:
        output_path
    """
    # 1. 收集统计信息
    print(f"[QDQ] 收集校准数据... ({num_batches} batches)")
    calibrator.collect(model, calibration_data, num_batches=num_batches)

    # 2. 计算 scale
    print(f"[QDQ] 计算量化参数...")
    scales = calibrator.compute_scales()
    print(f"[QDQ] {len(scales)} 层获得量化 scale")

    # 3. 插入 QDQ 节点
    print(f"[QDQ] 插入 QDQ 节点...")
    insert_qdq(onnx_path, output_path, scales, op_types=op_types)

    print(f"[QDQ] ✅ 量化 ONNX 已保存到 {output_path}")
    return output_path
