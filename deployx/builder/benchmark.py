"""
性能基准测试模块

对比 PyTorch 原始模型 vs TensorRT Engine 的推理延迟和吞吐量。
"""

import torch
import tensorrt as trt
import time
from typing import Dict, Optional, Any

# 检测 TRT 版本
TRT_VERSION = int(trt.__version__.split('.')[0])


def benchmark_engine(
    engine_path: str,
    model_info: dict,
    num_warmup: int = 50,
    num_iter: int = 1000,
    torch_model: Optional[Any] = None,
    example_input: Optional[Any] = None,
) -> Dict:
    """
    测量 TRT Engine 的推理延迟，可选和 PyTorch 对比

    参数:
        engine_path:    TRT engine 路径
        model_info:     模型信息字典
        num_warmup:     预热次数
        num_iter:       正式计时迭代次数
        torch_model:    可选的 PyTorch 模型（用于对比）
        example_input:  模型的样例输入

    返回:
        {
            'pytorch_latency_ms': float | None,   # None = 未测量
            'trt_latency_ms': float,
            'speedup': float | None,               # None = 无法计算
            'trt_throughput_fps': float,
        }
    """
    # TRT 推理
    trt_latency = _benchmark_trt(engine_path, model_info, num_warmup, num_iter)

    # PyTorch baseline — 只有在传了模型和输入时才测量
    pytorch_latency = None
    speedup = None

    if torch_model is not None and example_input is not None:
        pytorch_latency = _benchmark_torch(
            torch_model, example_input, num_warmup, num_iter
        )
        speedup = pytorch_latency / trt_latency if pytorch_latency > 0 else None

    return {
        'pytorch_latency_ms': round(pytorch_latency, 2) if pytorch_latency else None,
        'trt_latency_ms': round(trt_latency, 2),
        'speedup': round(speedup, 1) if speedup else None,
        'trt_throughput_fps': round(1000.0 / trt_latency, 1),
    }


def _benchmark_trt(
    engine_path: str, model_info: dict, warmup: int, iterations: int
) -> float:
    """TRT engine 延迟测试（兼容 TRT 8.x / 10+）"""
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()

    # 分配 IO buffer — 适配 TRT 版本
    if TRT_VERSION >= 10:
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            shape = engine.get_tensor_shape(name)
            dtype = engine.get_tensor_dtype(name)
            actual_shape = tuple(s if s != -1 else 1 for s in shape)
            dtype_map = {
                trt.DataType.FLOAT: torch.float32,
                trt.DataType.HALF: torch.float16,
                trt.DataType.INT32: torch.int32,
            }
            tensor = torch.zeros(actual_shape, dtype=dtype_map[dtype], device='cuda')
            context.set_tensor_address(name, tensor.data_ptr())
    else:
        # TRT 8.x: 旧 binding API
        bindings = []
        for i in range(engine.num_bindings):
            shape = engine.get_binding_shape(i)
            dtype = engine.get_binding_dtype(i)
            actual_shape = tuple(s if s != -1 else 1 for s in shape)
            dtype_map = {
                trt.DataType.FLOAT: torch.float32,
                trt.DataType.HALF: torch.float16,
                trt.DataType.INT32: torch.int32,
            }
            tensor = torch.zeros(actual_shape, dtype=dtype_map[dtype], device='cuda')
            bindings.append(tensor.data_ptr())
        # TRT 8.x 用 execute_async_v2 + bindings

    stream = torch.cuda.Stream()

    # Warmup
    for _ in range(warmup):
        if TRT_VERSION >= 10:
            context.execute_async_v3(stream.cuda_stream)
        else:
            context.execute_async_v2(bindings, stream.cuda_stream)
    stream.synchronize()

    # 正式计时
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(iterations):
        if TRT_VERSION >= 10:
            context.execute_async_v3(stream.cuda_stream)
        else:
            context.execute_async_v2(bindings, stream.cuda_stream)

    stream.synchronize()
    t1 = time.perf_counter()

    return (t1 - t0) / iterations * 1000.0  # ms


def _benchmark_torch(
    model, example_input, warmup: int, iterations: int
) -> float:
    """PyTorch 模型延迟测试"""
    model.eval()
    model = model.cuda()

    # 把输入搬到 GPU
    if isinstance(example_input, torch.Tensor):
        inp = example_input.cuda()
        run = lambda: model(inp)
    elif isinstance(example_input, dict):
        inp = {k: v.cuda() for k, v in example_input.items()}
        # 尝试两种传参
        try:
            model(**inp)
            run = lambda: model(**inp)
        except TypeError:
            run = lambda: model(inp)
    elif isinstance(example_input, (list, tuple)):
        inp = [x.cuda() if isinstance(x, torch.Tensor) else x for x in example_input]
        run = lambda: model(*inp)
    else:
        raise TypeError(f"不支持的输入类型: {type(example_input)}")

    with torch.no_grad():
        # Warmup
        for _ in range(warmup):
            run()
        torch.cuda.synchronize()

        # 正式计时
        t0 = time.perf_counter()
        for _ in range(iterations):
            run()
        torch.cuda.synchronize()
        t1 = time.perf_counter()

    return (t1 - t0) / iterations * 1000.0  # ms
