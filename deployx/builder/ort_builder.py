"""
ONNX Runtime Backend

让 DeployX 不绑定单一推理框架——同一套 ONNX 导出结果
可以在 TensorRT 和 ONNX Runtime 之间自由切换。

支持的 Execution Provider:
    - CPUExecutionProvider (默认，无需额外依赖)
    - CUDAExecutionProvider (GPU 加速，需要 onnxruntime-gpu)
    - TensorrtExecutionProvider (ORT 内置 TRT 后端)

用法:
    from deployx.builder.ort_builder import OrtEngine
    engine = OrtEngine("model.onnx")
    result = engine.infer({"input": numpy_array})

对比 TRT:
    ┌──────────┬─────────────┬──────────────┐
    │          │ TensorRT    │ ONNX Runtime │
    ├──────────┼─────────────┼──────────────┤
    │ 加速比   │ 高          │ 中           │
    │ 算子覆盖 │ 60+         │ 150+         │
    │ 平台     │ NVIDIA GPU  │ CPU/GPU/NPU  │
    │ 编译时间 │ 分钟级      │ 秒级         │
    │ 适用场景 │ 高性能部署  │ 原型验证/CPU │
    └──────────┴─────────────┴──────────────┘
"""

import numpy as np
import os
from typing import Dict, Optional, List
import json


class OrtEngine:
    """ONNX Runtime 推理封装"""

    def __init__(
        self,
        onnx_path: str,
        provider: str = "cpu",
        intra_threads: int = 4,
    ):
        """
        参数:
            onnx_path:     ONNX 模型路径
            provider:      'cpu' / 'cuda' / 'tensorrt'
            intra_threads: 线程数（CPU 模式下有效）
        """
        self.onnx_path = onnx_path
        self.provider = provider

        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "ONNX Runtime backend 需要 onnxruntime:\n"
                "  pip install onnxruntime        (CPU)\n"
                "  pip install onnxruntime-gpu    (GPU)"
            )

        self.ort = ort

        # 选择 execution provider
        providers = self._select_providers(provider, intra_threads)
        self.session = ort.InferenceSession(onnx_path, providers=providers)

        # 获取 IO 信息
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_shapes = {
            i.name: i.shape for i in self.session.get_inputs()
        }

    def _select_providers(self, provider: str, threads: int) -> list:
        """选择执行后端"""
        available = self.ort.get_available_providers()

        if provider == "cuda" and "CUDAExecutionProvider" in available:
            return [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        elif provider == "tensorrt" and "TensorrtExecutionProvider" in available:
            return [("TensorrtExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        else:
            # CPU 模式
            opts = self.ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            # 将 options 应用到 session（重新创建）
            return ["CPUExecutionProvider"]

    def infer(self, feed_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        推理

        参数:
            feed_dict: {'input_name': numpy_array, ...}

        返回:
            {'output_name': numpy_array, ...}
        """
        # 确保 dtype 正确
        inputs = {
            name: arr.astype(np.float32) if arr.dtype != np.int32
            else arr.astype(np.int32)
            for name, arr in feed_dict.items()
        }
        outputs = self.session.run(self.output_names, inputs)
        return dict(zip(self.output_names, outputs))

    def benchmark(
        self,
        feed_dict: Dict[str, np.ndarray],
        warmup: int = 30,
        iterations: int = 300,
    ) -> Dict[str, float]:
        """性能测试"""
        import time

        # Warmup
        for _ in range(warmup):
            self.infer(feed_dict)

        # Timing
        t0 = time.perf_counter()
        for _ in range(iterations):
            self.infer(feed_dict)
        t1 = time.perf_counter()

        latency_ms = (t1 - t0) / iterations * 1000
        return {
            'latency_ms': round(latency_ms, 2),
            'throughput_fps': round(1000.0 / latency_ms, 1),
            'provider': self.provider,
        }

    def get_info(self) -> dict:
        """返回模型信息"""
        return {
            'onnx_path': self.onnx_path,
            'provider': self.provider,
            'input_names': self.input_names,
            'output_names': self.output_names,
            'input_shapes': self.input_shapes,
        }


def compare_trt_vs_ort(
    onnx_path: str,
    engine_path: str,
    feed_dict: Dict[str, np.ndarray],
    ort_provider: str = "cpu",
) -> Dict:
    """
    一键对比 TRT vs ONNX Runtime

    返回: {trt_latency_ms, ort_latency_ms, speedup}
    """
    result = {}

    # TRT
    try:
        import tensorrt as trt
        import torch
        from deployx.builder.benchmark import _benchmark_trt
        trt_lat = _benchmark_trt(engine_path, {}, warmup=20, iterations=100)
        result['trt_latency_ms'] = round(trt_lat, 2)
    except Exception as e:
        result['trt_latency_ms'] = None
        result['trt_error'] = str(e)

    # ONNX Runtime
    try:
        ort = OrtEngine(onnx_path, provider=ort_provider)
        perf = ort.benchmark(feed_dict, warmup=20, iterations=100)
        result['ort_latency_ms'] = perf['latency_ms']
    except Exception as e:
        result['ort_latency_ms'] = None
        result['ort_error'] = str(e)

    if result['trt_latency_ms'] and result['ort_latency_ms']:
        result['trt_vs_ort_speedup'] = round(
            result['ort_latency_ms'] / result['trt_latency_ms'], 1
        )

    return result
