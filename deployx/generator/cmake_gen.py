"""
CMakeLists.txt 生成器

为 C++ 推理代码自动生成 CMake 配置文件。
"""

import os
from datetime import datetime


def generate_cmake(output_dir: str, model_info: dict) -> str:
    """
    生成 CMakeLists.txt

    返回: 生成的 CMakeLists.txt 路径
    """
    cmake_content = f'''# CMakeLists.txt — 由 DeployX 自动生成
# 生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

cmake_minimum_required(VERSION 3.18)
project(DeployXInference LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- 查找 TensorRT ----
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${{TENSORRT_DIR}}/include
          /usr/include/x86_64-linux-gnu
          /usr/local/TensorRT/include
)

find_library(TENSORRT_LIBRARY nvinfer
    HINTS ${{TENSORRT_DIR}}/lib
          /usr/lib/x86_64-linux-gnu
          /usr/local/TensorRT/lib
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR "未找到 TensorRT! 请设置: -DTENSORRT_DIR=/path/to/TensorRT")
endif()

# ---- 查找 CUDA ----
find_package(CUDA REQUIRED)

# ---- 可执行文件 ----
add_executable(infer main.cpp trt_infer.h)

target_include_directories(infer PRIVATE
    ${{TENSORRT_INCLUDE_DIR}}
    ${{CUDA_INCLUDE_DIRS}}
)

target_link_libraries(infer
    ${{TENSORRT_LIBRARY}}
    ${{CUDA_LIBRARIES}}
    cudart
)

# ---- 编译选项 ----
target_compile_options(infer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_86>
    -O3
)
'''

    output_path = os.path.join(output_dir, "CMakeLists.txt")
    with open(output_path, 'w') as f:
        f.write(cmake_content)

    return output_path
