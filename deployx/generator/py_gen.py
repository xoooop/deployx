"""
Python 推理代码生成器

生成两种推理代码:
    1. PyTorch 版 (默认) — 依赖 torch + tensorrt, 可以直接用
    2. 纯 ctypes 版 (TODO) — 零依赖, 适合嵌入式, v0.2 实现
"""

import os
from datetime import datetime


def generate_py_code(output_dir: str, model_info: dict, engine_path: str) -> str:
    """
    生成 Python 推理代码 (PyTorch 版)

    返回: 生成的 py 文件路径
    """
    input_shape = model_info.get('input_shape', 'unknown')
    input_dtype = model_info.get('input_dtype', 'float32')

    # 处理 input_shape 的格式化
    if isinstance(input_shape, tuple):
        shape_str = str(list(input_shape))
    elif isinstance(input_shape, dict):
        shape_str = str({k: list(v) for k, v in input_shape.items()})
    else:
        shape_str = str(input_shape)

    py_code = f'''"""
TensorRT 推理脚本 — 由 DeployX 自动生成
生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

用法:
    python infer.py model.trt input.npy   # 用文件输入
    python infer.py model.trt              # 随机输入测速

依赖: torch, tensorrt (不需要完整 PyTorch 训练环境)
"""

from __future__ import annotations

import numpy as np
import os
import sys
import time


class TrtInfer:
    """TensorRT 推理封装 (依赖 torch + tensorrt)"""

    def __init__(self, engine_path: str):
        import tensorrt as trt
        import torch

        self.torch = torch
        self.trt = trt

        # 加载 engine
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        # 发现 IO tensor
        self.inputs: dict[str, torch.Tensor] = {{}}
        self.outputs: dict[str, torch.Tensor] = {{}}
        self._allocate_buffers()

        self.stream = torch.cuda.Stream()

    def _allocate_buffers(self):
        """遍历 engine IO 并分配 GPU buffer"""
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = self.engine.get_tensor_dtype(name)
            mode = self.engine.get_tensor_mode(name)

            # 动态维度 -1 → 1
            actual_shape = tuple(s if s != -1 else 1 for s in shape)

            dtype_map = {{
                self.trt.DataType.FLOAT: self.torch.float32,
                self.trt.DataType.HALF: self.torch.float16,
                self.trt.DataType.INT32: self.torch.int32,
            }}
            tensor = self.torch.zeros(actual_shape,
                                       dtype=dtype_map[dtype],
                                       device='cuda')

            if mode == self.trt.TensorIOMode.INPUT:
                self.inputs[name] = tensor
            else:
                self.outputs[name] = tensor

    def infer(self, feed_dict: dict) -> dict:
        """
        推理

        参数:
            feed_dict: {{'input_name': numpy_array, ...}}

        返回:
            {{'output_name': numpy_array, ...}}
        """
        # 设置输入
        for name, tensor in self.inputs.items():
            if name in feed_dict:
                data = feed_dict[name]
                # numpy → torch → GPU
                if isinstance(data, np.ndarray):
                    src = self.torch.from_numpy(data).cuda()
                else:
                    src = data
                # 拷贝到预分配 buffer
                tensor.copy_(src.reshape(tensor.shape))
            self.context.set_tensor_address(name, tensor.data_ptr())

        # 设置输出
        for name, tensor in self.outputs.items():
            self.context.set_tensor_address(name, tensor.data_ptr())

        # 执行
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()

        # 收集输出
        result = {{}}
        for name, tensor in self.outputs.items():
            result[name] = tensor.cpu().numpy()

        return result


def main():
    if len(sys.argv) < 2:
        print(f"用法: {{sys.argv[0]}} <engine.trt> [input.npy]")
        sys.exit(1)

    engine = TrtInfer(sys.argv[1])

    # 准备输入 — 预期 shape: {shape_str}
    input_shapes = {shape_str}
    dummy_inputs = {{}}
    for name, tensor in engine.inputs.items():
        shape = tuple(tensor.shape)
        if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
            data = np.load(sys.argv[2])
            dummy_inputs[name] = data.astype(np.float32)
        else:
            dummy_inputs[name] = np.random.randn(*shape).astype(np.float32)
        print(f"输入 [{{name}}]: {{dummy_inputs[name].shape}}")

    # 预热
    print("预热中...")
    for _ in range(10):
        engine.infer(dummy_inputs)

    # 计时
    print("计时中...")
    t0 = time.perf_counter()
    for _ in range(100):
        engine.infer(dummy_inputs)
    t1 = time.perf_counter()

    latency_ms = (t1 - t0) / 100 * 1000
    print(f"\\n平均延迟: {{latency_ms:.2f}} ms")
    print(f"吞吐量:   {{1000/latency_ms:.1f}} FPS")

    # 保存一次输出供检查
    result = engine.infer(dummy_inputs)
    for name, arr in result.items():
        print(f"输出 [{{name}}]: shape={{arr.shape}}, "
              f"mean={{arr.mean():.4f}}, std={{arr.std():.4f}}")


if __name__ == "__main__":
    main()
'''

    output_path = os.path.join(output_dir, "infer.py")
    with open(output_path, 'w') as f:
        f.write(py_code)

    return output_path
