"""
TensorRT Engine 构建模块

封装 TensorRT 的 builder → network → engine 流程。
支持 FP32 / FP16 / INT8 三种精度。

TRT 版本兼容:
    - TRT 8.x: 旧 API (BuilderFlag, EXPLICIT_BATCH)
    - TRT 10.x+: 新 API (默认 explicit batch, 无 BuilderFlag)
    本模块自动检测版本并使用对应 API
"""

import tensorrt as trt
import os
from typing import Optional

# 检测 TRT 版本以适配 API
TRT_VERSION = int(trt.__version__.split('.')[0])


class TRTLogger(trt.ILogger):
    """TensorRT 日志回调"""
    def __init__(self):
        super().__init__()
        self.messages = []

    def log(self, severity, msg):
        if severity != trt.ILogger.VERBOSE:
            self.messages.append(msg)


def build_trt_engine(
    onnx_path: str,
    engine_path: str,
    precision: str = "fp16",
    batch_size: int = 1,
    workspace_gb: int = 4,
    max_pillars: Optional[int] = None,
) -> str:
    """
    从 ONNX 构建 TensorRT Engine

    参数:
        onnx_path:     ONNX 模型路径
        engine_path:   TRT engine 保存路径
        precision:     'fp32' / 'fp16' / 'int8'
        batch_size:    最大 batch size
        workspace_gb:  构建时 workspace 上限 (GB)
        max_pillars:   3D 点云模型的最大 pillar 数 (可选)

    返回:
        engine_path
    """
    logger = TRTLogger()
    builder = trt.Builder(logger)
    network_flags = 0

    # === TRT 版本适配 ===
    if TRT_VERSION >= 10:
        # TRT 10+: 创建 network 时不需要传 EXPLICIT_BATCH flag
        network = builder.create_network(network_flags)
    else:
        # TRT 8.x: 需要显式指定 EXPLICIT_BATCH
        network_flags |= 1 << 0  # EXPLICIT_BATCH
        network = builder.create_network(network_flags)

    # ONNX Parser
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, 'rb') as f:
        onnx_data = f.read()

    if not parser.parse(onnx_data):
        errors = []
        for i in range(parser.num_errors):
            errors.append(parser.get_error(i))
        raise RuntimeError(f"ONNX 解析失败:\n" + "\n".join(str(e) for e in errors))

    # === 精度配置 ===
    config = builder.create_builder_config()

    # workspace 大小: TRT 8.x → config.max_workspace_size
    #                 TRT 10+ → config.set_memory_pool_limit
    workspace_bytes = workspace_gb * (1024 ** 3)
    if hasattr(config, 'set_memory_pool_limit'):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    elif hasattr(config, 'max_workspace_size'):
        config.max_workspace_size = workspace_bytes
    # else: 无法设置，跳过（TRT 某些版本自动管理）

    # === 精度设置 ===
    # TRT 8.x / 10.x: 有 BuilderFlag.FP16 和 BuilderFlag.INT8
    # TRT 11+:     BuilderFlag 被删除，改用 config.precision 或构建时网络已含 FP16 节点
    if TRT_VERSION >= 11:
        # TRT 11+: BuilderFlag 不存在，必须在 ONNX 导出时就插入 FP16 cast 节点，
        # 或者依赖 builder 的自动精度选择。
        # 当前做法: 如果能设置 flag 就设置，不能就跳过（用户需自行确保 ONNX 已含 FP16 路径）
        try:
            config.set_flag(trt.BuilderFlag.FP16)
        except (AttributeError, TypeError):
            # TRT 11 彻底没有这个枚举，留空——精度由 ONNX 图决定
            pass
    else:
        # TRT 8.x / 10.x: 传统方式
        if precision in ("fp16", "int8"):
            config.set_flag(trt.BuilderFlag.FP16)
        if precision == "int8":
            config.set_flag(trt.BuilderFlag.INT8)

    # === 设置优化配置 (Optimization Profile) ===
    # 对于动态维度，需要告诉 TRT 输入的可能范围
    profile = builder.create_optimization_profile()

    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shape = inp.shape
        name = inp.name

        # 处理动态维度: 用 opt_batch / max_batch 替换 -1
        min_shape = []
        opt_shape = []
        max_shape = []

        for d in shape:
            if d == -1:
                min_shape.append(1)
                opt_shape.append(batch_size)
                max_shape.append(batch_size * 2)
            elif d == 12000 and max_pillars:  # PointPillars 场景
                min_shape.append(max_pillars)
                opt_shape.append(max_pillars)
                max_shape.append(max_pillars)
            else:
                min_shape.append(d)
                opt_shape.append(d)
                max_shape.append(d)

        profile.set_shape(name, min_shape, opt_shape, max_shape)

    config.add_optimization_profile(profile)

    # === 构建 Engine ===
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TRT engine 构建失败")

    with open(engine_path, 'wb') as f:
        # TRT 11: .nbytes  ;  TRT 旧版: len()
        data = serialized.nbytes if hasattr(serialized, 'nbytes') else len(serialized)
        f.write(bytes(serialized))

    return engine_path


def get_engine_info(engine_path: str) -> dict:
    """读取 engine 文件信息（不反序列化）"""
    size_bytes = os.path.getsize(engine_path)

    logger = TRTLogger()
    runtime = trt.Runtime(logger)
    with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    info = {
        'file_size_mb': size_bytes / (1024 * 1024),
        'num_bindings': engine.num_io_tensors if TRT_VERSION >= 10 else engine.num_bindings,
        'inputs': [],
        'outputs': [],
        'num_layers': engine.num_layers,
    }

    # 获取 IO 信息
    if TRT_VERSION >= 10:
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            shape = engine.get_tensor_shape(name)
            dtype = engine.get_tensor_dtype(name)
            mode = engine.get_tensor_mode(name)
            entry = {'name': name, 'shape': tuple(shape), 'dtype': str(dtype)}
            if mode == trt.TensorIOMode.INPUT:
                info['inputs'].append(entry)
            else:
                info['outputs'].append(entry)
    else:
        for i in range(engine.num_bindings):
            name = engine.get_binding_name(i)
            shape = engine.get_binding_shape(i)
            dtype = engine.get_binding_dtype(i)
            is_input = engine.binding_is_input(i)
            entry = {'name': name, 'shape': tuple(shape), 'dtype': str(dtype)}
            if is_input:
                info['inputs'].append(entry)
            else:
                info['outputs'].append(entry)

    return info
