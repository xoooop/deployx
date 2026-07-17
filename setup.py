"""
DeployX — 一键模型部署工具

用法:
    pip install deployx
    deployx deploy model.pt --preset resnet18

开源协议: Apache 2.0
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="deployx",
    version="0.1.0",
    author="xoooop",
    description="PyTorch 模型一键部署到 TensorRT",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/xoooop/deployx",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.12",
        "onnx>=1.12",
        "onnxsim",
        "numpy<2",
        "click>=8.0",
        "pyyaml",
    ],
    extras_require={
        "cuda": ["cuda-python"],
        "dev": ["pytest", "black", "mypy"],
        "all": ["cuda-python", "pytest", "black", "mypy", "fvcore"],
    },
    entry_points={
        "console_scripts": [
            "deployx=deployx.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
