"""
Dockerfile 生成器

根据模型信息 + engine 路径，自动生成可直接部署的 Docker 镜像配置。

支持:
    - 基础镜像: nvidia/cuda (自动匹配 CUDA 版本)
    - TensorRT 运行时安装
    - 推理代码 + engine 打包
    - CPU fallback: ONNX Runtime 推理 (不需要 GPU)

用法:
    gen = DockerGenerator(
        engine_path="./engine_fp16.trt",
        model_info={'input_shape': (1,3,224,224), ...},
    )
    gen.generate(output_dir="./output/")
"""

import os
from datetime import datetime
from typing import Optional, Dict


class DockerGenerator:
    """
    Dockerfile 生成器

    生成的镜像分层:
        base (nvidia/cuda) → TRT runtime → app code → engine
    """

    def __init__(
        self,
        engine_path: str,
        model_info: dict,
        cuda_version: str = "11.8",
        trt_version: str = "8.6",
        port: int = 8000,
        app_name: str = "deployx_infer",
    ):
        self.engine_path = engine_path
        self.model_info = model_info
        self.cuda_version = cuda_version
        self.trt_version = trt_version
        self.port = port
        self.app_name = app_name
        self.engine_name = os.path.basename(engine_path)

    def generate(self, output_dir: str) -> str:
        """
        生成所有 Docker 相关文件

        产出:
            Dockerfile
            docker-compose.yml
            .dockerignore
            docker_build.sh

        返回: Dockerfile 路径
        """
        os.makedirs(output_dir, exist_ok=True)

        self._write_dockerfile(output_dir)
        self._write_compose(output_dir)
        self._write_dockerignore(output_dir)
        self._write_build_script(output_dir)

        return os.path.join(output_dir, "Dockerfile")

    def _write_dockerfile(self, dir: str) -> str:
        """生成 Dockerfile"""
        cmds = self._build_commands()
        path = os.path.join(dir, "Dockerfile")

        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(cmds) + '\n')

        return path

    def _build_commands(self) -> list:
        """构建 Dockerfile 指令列表"""
        trt_major = self.trt_version.split('.')[0]

        lines = [
            f"# Dockerfile — 由 DeployX 自动生成",
            f"# 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"# 模型: {self.engine_name}",
            "",
            f"# ── Stage 1: 基础镜像 ──",
            f"FROM nvidia/cuda:{self.cuda_version}-runtime-ubuntu22.04",
            "",
            f"ENV DEBIAN_FRONTEND=noninteractive",
            f"ENV PYTHONUNBUFFERED=1",
            "",
            f"# ── 安装系统依赖 ──",
            f"RUN apt-get update && apt-get install -y --no-install-recommends \\",
            f"    python3 python3-pip python3-numpy \\",
            f"    libstdc++6 libgl1 libgomp1 \\",
            f"    && rm -rf /var/lib/apt/lists/*",
            "",
            f"# ── 安装 TensorRT Runtime ──",
            f"# 从 NVIDIA 官方 apt 源安装",
            f"RUN apt-get update && apt-get install -y --no-install-recommends \\",
            f"    gnupg wget \\",
            f"    && wget -qO- https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/3bf863cc.pub | apt-key add - \\",
            f"    && wget -qO /etc/apt/sources.list.d/nvidia-tensorrt.list \\",
            f"        https://developer.download.nvidia.com/compute/machine-learning/repos/ubuntu2204/x86_64/nvidia-machine-learning-repo-ubuntu2204_1.0.0-1_amd64.deb \\",
            f"    && apt-get update \\",
            f"    && apt-get install -y libnvinfer{trt_major} libnvinfer-plugin{trt_major} \\",
            f"    && rm -rf /var/lib/apt/lists/*",
            "",
            f"# ── 安装 Python 依赖 ──",
            f"RUN pip install numpy onnxruntime",
            "",
            f"# ── 复制应用 ──",
            f"WORKDIR /app",
            f"COPY infer.py /app/",
            f"COPY {self.engine_name} /app/",
            f"",
            f"# ── 健康检查 ──",
            f"HEALTHCHECK --interval=30s --timeout=5s --retries=3 \\",
            f"    CMD python3 -c 'import os; assert os.path.exists(\"/app/{self.engine_name}\")'",
            f"",
            f"# ── 入口 ──",
            f"ENTRYPOINT [\"python3\", \"/app/infer.py\", \"/app/{self.engine_name}\"]",
        ]
        return lines

    def _write_compose(self, dir: str) -> str:
        """生成 docker-compose.yml"""
        path = os.path.join(dir, "docker-compose.yml")
        content = f"""# docker-compose.yml — 由 DeployX 自动生成

version: "3.8"

services:
  {self.app_name}:
    build: .
    image: {self.app_name}:latest
    container_name: {self.app_name}
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      - CUDA_VISIBLE_DEVICES=0
    volumes:
      - ./data:/app/data:ro
    ports:
      - "{self.port}:8000"
    restart: unless-stopped
"""
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return path

    def _write_dockerignore(self, dir: str) -> str:
        """生成 .dockerignore"""
        path = os.path.join(dir, ".dockerignore")
        content = """# .dockerignore — 由 DeployX 自动生成

*.pyc
__pycache__/
.git
tests/
docs/
*.md
deployx_output/
debug/
"""
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return path

    def _write_build_script(self, dir: str) -> str:
        """生成构建脚本"""
        path = os.path.join(dir, "docker_build.sh")
        content = f"""#!/bin/bash
# Docker 构建 & 运行脚本 — 由 DeployX 自动生成

set -e

docker build -t {self.app_name}:latest .

echo ""
echo "✅ 镜像构建完成: {self.app_name}:latest"
echo ""
echo "运行命令:"
echo "  docker run --gpus all -p {self.port}:8000 {self.app_name}:latest"
echo ""
echo "或使用 docker-compose:"
echo "  docker-compose up -d"
"""
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        os.chmod(path, 0o755)
        return path
