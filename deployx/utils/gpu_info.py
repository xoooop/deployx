"""GPU 信息检测"""

import subprocess
import ctypes
from typing import Dict


def get_gpu_info() -> Dict:
    """获取 GPU 信息 (名称、显存、CUDA 版本)"""
    info = {
        'name': 'Unknown',
        'memory_gb': 0.0,
        'cuda_version': 'Unknown',
        'compute_capability': 'Unknown',
    }

    try:
        # 方法 1: nvidia-smi
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,compute_cap',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0 and result.stdout.strip():
            parts = result.stdout.strip().split(', ')
            info['name'] = parts[0]
            # 显存: 可能返回 "24576 MiB" 或 "24 GiB"
            mem_str = parts[1].replace(' MiB', '').replace(' GiB', '')
            if 'GiB' in parts[1]:
                info['memory_gb'] = float(mem_str)
            else:
                info['memory_gb'] = float(mem_str) / 1024.0
            info['compute_capability'] = parts[2] if len(parts) > 2 else 'Unknown'
    except Exception:
        pass

    # 方法 2: CUDA Runtime API
    try:
        cuda = ctypes.cdll.LoadLibrary('libcudart.so')
        version = ctypes.c_int()
        cuda.cudaRuntimeGetVersion(ctypes.byref(version))
        major = version.value // 1000
        minor = (version.value % 1000) // 10
        info['cuda_version'] = f'{major}.{minor}'
    except Exception:
        pass

    return info
