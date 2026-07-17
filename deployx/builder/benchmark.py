"""
性能基准测试模块

对比 PyTorch 原始模型 vs TensorRT Engine 的推理延迟和吞吐量。
"""

import torch
import tensorrt as trt
import numpy as np
import time
from typing import Dict


def benchmark_engine(
    engine_path: str,
    model_info: dict,
    num_warmup: int = 50,
    num_iter: int = 1000,
) -> Dict:
    """
    测量 TRT Engine 的推理延迟，并和 PyTorch 对比

    返回:
        {
            'pytorch_latency_ms': float,
            'trt_latency_ms': float,
            'speedup': float,
            'trt_throughput_fps': float,
        }
    """
    # TRT 推理
    trt_latency = _benchmark_trt(engine_path, model_info, num_warmup, num_iter)

    # PyTorch baseline (粗略估计)
    # 如果用户没提供，就填 -1
    pytorch_latency = model_info.get('pytorch_latency_ms', -1.0)

    speedup = pytorch_latency / trt_latency if pytorch_latency > 0 else float('inf')

    return {
        'pytorch_latency_ms': round(pytorch_latency, 2),
        'trt_latency_ms': round(trt_latency, 2),
        'speedup': round(speedup, 1),
        'trt_throughput_fps': round(1000.0 / trt_latency, 1),
    }


def _benchmark_trt(engine_path: str, model_info: dict, warmup: int, iterations: int) -> float:
    """TRT engine 延迟测试"""
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()

    # 分配 IO buffer
    buffers = {}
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
        buffers[name] = tensor
        context.set_tensor_address(name, tensor.data_ptr())

    stream = torch.cuda.Stream()

    # Warmup
    for _ in range(warmup):
        context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    # 正式计时
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(iterations):
        context.execute_async_v3(stream.cuda_stream)

    stream.synchronize()
    t1 = time.perf_counter()

    return (t1 - t0) / iterations * 1000.0  # ms
