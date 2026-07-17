"""
Python 推理代码生成器

生成的代码特点:
    - 纯 Python + numpy + ctypes 调用 (不需要 PyTorch)
    - 适合在嵌入式环境运行 (没有 torch 依赖)
    - RAII 风格的 engine 管理
"""

import os
from datetime import datetime


def generate_py_code(output_dir: str, model_info: dict, engine_path: str) -> str:
    """
    生成 Python 推理代码

    返回: 生成的 py 文件路径
    """
    input_shape = model_info.get('input_shape', 'unknown')
    input_dtype = model_info.get('input_dtype', 'float32')

    py_code = f'''"""
TensorRT 推理脚本 — 由 DeployX 自动生成
生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

用法:
    python infer.py model.trt input.npy
"""

import numpy as np
import ctypes
import os
import sys
import time


class TrtEngine:
    """TensorRT Engine 推理封装 (纯 ctypes, 不依赖 PyTorch)"""

    def __init__(self, engine_path: str):
        # 加载 TRT 共享库
        trt_paths = [
            "/usr/lib/x86_64-linux-gnu/libnvinfer.so",
            "/usr/local/TensorRT/lib/libnvinfer.so",
            os.path.join(os.environ.get("TENSORRT_DIR", ""), "lib/libnvinfer.so"),
        ]
        self._lib = None
        for path in trt_paths:
            if os.path.exists(path):
                self._lib = ctypes.cdll.LoadLibrary(path)
                break
        if self._lib is None:
            raise RuntimeError("找不到 libnvinfer.so，请安装 TensorRT")

        # 读取 engine 文件
        with open(engine_path, "rb") as f:
            self._engine_data = f.read()

        # TODO: 使用 ctypes 调用 TRT C API
        # 当前先提供框架，完整实现需要绑定所有 C API
        print(f"[DeployX] Engine 加载完成: {{engine_path}}")

    def infer(self, input_data: np.ndarray) -> np.ndarray:
        """推理"""
        # TODO: 完整的 ctypes TRT 推理实现
        raise NotImplementedError("Python 推理将在 v0.2 实现完整 ctypes 绑定")

    def __del__(self):
        pass  # RAII: ctypes 自动管理


def main():
    if len(sys.argv) < 2:
        print(f"用法: {{sys.argv[0]}} <engine.trt> [input.npy]")
        sys.exit(1)

    engine = TrtEngine(sys.argv[1])

    # 生成随机输入 (实际使用时替换为真实数据)
    input_shape = {list(input_shape) if isinstance(input_shape, tuple) else '...'}
    dummy_input = np.random.randn(*input_shape).astype(np.float32)
    print(f"输入 shape: {{dummy_input.shape}}")

    # 预热
    for _ in range(10):
        engine.infer(dummy_input)

    # 计时
    t0 = time.perf_counter()
    for _ in range(100):
        engine.infer(dummy_input)
    t1 = time.perf_counter()

    latency_ms = (t1 - t0) / 100 * 1000
    print(f"平均延迟: {{latency_ms:.2f}} ms")
    print(f"吞吐量:   {{1000/latency_ms:.1f}} FPS")


if __name__ == "__main__":
    main()
'''

    output_path = os.path.join(output_dir, "infer.py")
    with open(output_path, 'w') as f:
        f.write(py_code)

    return output_path
