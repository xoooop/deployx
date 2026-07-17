"""
C++ 推理代码生成器

根据模型信息自动生成:
    - infer.cpp:      完整的 C++ 推理代码
    - trt_infer.h:    RAII 封装的 TRT Engine 类
    - main.cpp:       命令行入口（读取输入 → 推理 → 输出）
"""

import os
from datetime import datetime


def generate_cpp_code(output_dir: str, model_info: dict, engine_path: str) -> str:
    """
    生成 C++ 推理代码

    返回: 生成的 cpp 文件路径
    """
    input_shape = model_info.get('input_shape', 'unknown')
    output_shape = model_info.get('output_shape', 'unknown')
    input_dtype = model_info.get('input_dtype', 'float32')

    # C++ 类型映射
    ctype_map = {'float32': 'float', 'float16': 'half', 'int32': 'int32_t', 'int64': 'int64_t'}
    ctype = ctype_map.get(input_dtype, 'float')

    # 计算输入/输出大小
    if isinstance(input_shape, tuple):
        input_size = 1
        for d in input_shape:
            input_size *= d
    else:
        input_size = 0

    if isinstance(output_shape, tuple):
        output_size = 1
        for d in output_shape:
            output_size *= d
    elif isinstance(output_shape, dict):
        # dict 输出（如检测头），取第一个 tensor 的大小
        first_val = next(iter(output_shape.values()), (1,))
        output_size = 1
        for d in first_val:
            output_size *= d
    elif isinstance(output_shape, list) and len(output_shape) > 0:
        output_size = 1
        for d in output_shape[0]:
            output_size *= d
    else:
        output_size = 0  # 无法推断，标记留空

    header_code = f'''/**
 * TensorRT 推理头文件 — 由 DeployX 自动生成
 * 生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
 */

#pragma once

#include <cuda_runtime.h>
#include <NvInfer.h>
#include <memory>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>

class TrtEngine {{
public:
    TrtEngine(const std::string& engine_path) {{
        // Logger
        logger_ = std::make_unique<Logger>();

        // Runtime
        runtime_ = std::unique_ptr<nvinfer1::IRuntime>(
            nvinfer1::createInferRuntime(*logger_)
        );

        // 反序列化 Engine
        std::ifstream file(engine_path, std::ios::binary);
        file.seekg(0, std::ios::end);
        size_t size = file.tellg();
        file.seekg(0, std::ios::beg);

        std::vector<char> buffer(size);
        file.read(buffer.data(), size);

        engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
            runtime_->deserializeCudaEngine(buffer.data(), size)
        );

        context_ = std::unique_ptr<nvinfer1::IExecutionContext>(
            engine_->createExecutionContext()
        );

        // 分配 IO buffer
        allocate_buffers();
    }}

    ~TrtEngine() {{
        for (auto& buf : gpu_buffers_) {{
            cudaFree(buf);
        }}
    }}

    // 禁止拷贝
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    // 推理
    void infer(const {ctype}* input, {ctype}* output) {{
        // 拷贝输入到 GPU
        cudaMemcpyAsync(gpu_buffers_[0], input,
                        input_size_ * sizeof({ctype}),
                        cudaMemcpyHostToDevice, stream_);

        // 设置 tensor 地址
        context_->setTensorAddress("input", gpu_buffers_[0]);
        context_->setTensorAddress("output", gpu_buffers_[1]);

        // 执行
        context_->execute_async_v3(stream_);

        // 拷贝输出回 CPU
        cudaMemcpyAsync(output, gpu_buffers_[1],
                        output_size_ * sizeof({ctype}),
                        cudaMemcpyDeviceToHost, stream_);

        cudaStreamSynchronize(stream_);
    }}

private:
    class Logger : public nvinfer1::ILogger {{
        void log(Severity severity, const char* msg) noexcept override {{
            if (severity <= Severity::kWARNING) {{
                std::cerr << "[TRT] " << msg << std::endl;
            }}
        }}
    }};

    void allocate_buffers() {{
        // 输入 buffer
        input_size_ = {input_size};
        output_size_ = {output_size};

        void* in_buf = nullptr;
        cudaMalloc(&in_buf, input_size_ * sizeof({ctype}));
        gpu_buffers_.push_back(in_buf);

        void* out_buf = nullptr;
        cudaMalloc(&out_buf, output_size_ * sizeof({ctype}));
        gpu_buffers_.push_back(out_buf);
    }}

    std::unique_ptr<Logger> logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::vector<void*> gpu_buffers_;
    size_t input_size_;
    size_t output_size_;
    cudaStream_t stream_ = 0;
}};
'''

    main_code = f'''/**
 * 推理入口 — 由 DeployX 自动生成
 *
 * 编译:
 *   mkdir build && cd build
 *   cmake .. && make -j$(nproc)
 *
 * 运行:
 *   ./infer model.trt input.bin
 */

#include "trt_infer.h"
#include <chrono>

int main(int argc, char* argv[]) {{
    if (argc < 3) {{
        std::cerr << "用法: " << argv[0] << " <engine.trt> <input.bin>" << std::endl;
        return 1;
    }}

    // 加载 Engine
    std::cout << "加载 Engine: " << argv[1] << std::endl;
    TrtEngine engine(argv[1]);

    // 读输入数据
    std::vector<{ctype}> input({input_size});
    std::ifstream fin(argv[2], std::ios::binary);
    fin.read(reinterpret_cast<char*>(input.data()), input.size() * sizeof({ctype}));

    // 分配输出
    std::vector<{ctype}> output({output_size});

    // 推理
    auto t0 = std::chrono::high_resolution_clock::now();
    engine.infer(input.data(), output.data());
    auto t1 = std::chrono::high_resolution_clock::now();

    auto latency = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    std::cout << "推理延迟: " << latency / 1000.0 << " ms" << std::endl;

    return 0;
}}
'''

    # 写入文件
    header_path = os.path.join(output_dir, "trt_infer.h")
    main_path = os.path.join(output_dir, "main.cpp")

    with open(header_path, 'w') as f:
        f.write(header_code)
    with open(main_path, 'w') as f:
        f.write(main_code)

    return main_path
