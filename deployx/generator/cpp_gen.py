"""
C++ 推理代码生成器

根据模型信息自动生成:
    - trt_infer.h:    RAII 封装的 TRT Engine 类（头文件）
    - main.cpp:       命令行入口

多输入模型（如 PointPillars）自动适配——不再硬编码 input/output 名称。
"""

import os
from datetime import datetime


def generate_cpp_code(output_dir: str, model_info: dict, engine_path: str) -> str:
    """
    生成 C++ 推理代码

    返回: 生成的 main.cpp 路径
    """
    input_shape = model_info.get('input_shape', 'unknown')

    # 判断是单输入还是多输入
    if isinstance(input_shape, dict):
        is_multi_input = True
        input_names = list(input_shape.keys())
        input_sizes = []
        for name in input_names:
            shape = input_shape[name]
            s = 1
            for d in shape:
                s *= d
            input_sizes.append((name, s))
    elif isinstance(input_shape, tuple):
        is_multi_input = False
        input_names = ['input']
        s = 1
        for d in input_shape:
            s *= d
        input_sizes = [('input', s)]
    else:
        is_multi_input = False
        input_names = ['input']
        input_sizes = [('input', 0)]

    # 输出大小（保守：用输入大小占位，实际应该从 engine 读）
    output_shape = model_info.get('output_shape', 'unknown')
    if isinstance(output_shape, tuple):
        output_size = 1
        for d in output_shape:
            output_size *= d
    elif isinstance(output_shape, dict):
        first_val = next(iter(output_shape.values()), (1,))
        output_size = 1
        for d in first_val:
            output_size *= d
    elif isinstance(output_shape, list) and len(output_shape) > 0:
        output_size = 1
        for d in output_shape[0]:
            output_size *= d
    else:
        output_size = 0

    # ---- trt_infer.h ----
    header_code = _gen_header(input_sizes, output_size)

    # ---- main.cpp ----
    main_code = _gen_main(input_sizes, output_size, is_multi_input)

    header_path = os.path.join(output_dir, "trt_infer.h")
    main_path = os.path.join(output_dir, "main.cpp")

    with open(header_path, 'w') as f:
        f.write(header_code)
    with open(main_path, 'w') as f:
        f.write(main_code)

    return main_path


def _gen_header(input_sizes: list, output_size: int) -> str:
    """生成 trt_infer.h"""
    total_input = sum(s for _, s in input_sizes)

    code = f'''/**
 * TensorRT 推理头文件 — 由 DeployX 自动生成
 * 生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
 *
 * 输入: {len(input_sizes)} 个 tensor {[name for name, _ in input_sizes]}
 * 输出: 1 个 tensor ({output_size} 元素)
 */

#pragma once

#include <cuda_runtime.h>
#include <NvInfer.h>
#include <memory>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <cstring>

class TrtEngine {{
public:
    TrtEngine(const std::string& engine_path) {{
        logger_ = std::make_unique<Logger>();

        runtime_ = std::unique_ptr<nvinfer1::IRuntime>(
            nvinfer1::createInferRuntime(*logger_)
        );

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

        // 从 engine 发现 IO tensor 名称
        discover_io();
        allocate_buffers();
    }}

    ~TrtEngine() {{
        for (auto& buf : gpu_buffers_) cudaFree(buf);
    }}

    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    int num_inputs() const {{ return input_names_.size(); }}
    const std::vector<std::string>& input_names() const {{ return input_names_; }}

    void infer(const std::vector<float*>& inputs, std::vector<float*>& outputs) {{
        // 拷贝输入
        for (size_t i = 0; i < inputs.size() && i < input_sizes_.size(); ++i) {{
            cudaMemcpyAsync(gpu_buffers_[i], inputs[i],
                            input_sizes_[i] * sizeof(float),
                            cudaMemcpyHostToDevice, stream_);
        }}

        // 设置 tensor 地址
        for (size_t i = 0; i < input_names_.size(); ++i)
            context_->setTensorAddress(input_names_[i].c_str(), gpu_buffers_[i]);
        for (size_t i = 0; i < output_names_.size(); ++i)
            context_->setTensorAddress(output_names_[i].c_str(),
                                       gpu_buffers_[input_names_.size() + i]);

        context_->execute_async_v3(stream_);

        // 拷贝输出
        for (size_t i = 0; i < outputs.size() && i < output_sizes_.size(); ++i) {{
            cudaMemcpyAsync(outputs[i], gpu_buffers_[input_names_.size() + i],
                            output_sizes_[i] * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_);
        }}

        cudaStreamSynchronize(stream_);
    }}

private:
    class Logger : public nvinfer1::ILogger {{
        void log(Severity severity, const char* msg) noexcept override {{
            if (severity <= Severity::kWARNING)
                std::cerr << "[TRT] " << msg << std::endl;
        }}
    }};

    void discover_io() {{
        for (int i = 0; i < engine_->num_io_tensors; ++i) {{
            const char* name = engine_->get_tensor_name(i);
            auto mode = engine_->get_tensor_mode(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {{
                input_names_.push_back(name);
            }} else {{
                output_names_.push_back(name);
            }}
        }}
    }}

    void allocate_buffers() {{
        for (const auto& name : input_names_) {{
            auto shape = engine_->get_tensor_shape(name.c_str());
            size_t size = 1;
            for (int d = 0; d < shape.nbDims; ++d)
                size *= (shape.d[d] > 0 ? shape.d[d] : 1);
            input_sizes_.push_back(size);

            void* buf = nullptr;
            cudaMalloc(&buf, size * sizeof(float));
            gpu_buffers_.push_back(buf);
        }}

        for (const auto& name : output_names_) {{
            auto shape = engine_->get_tensor_shape(name.c_str());
            size_t size = 1;
            for (int d = 0; d < shape.nbDims; ++d)
                size *= (shape.d[d] > 0 ? shape.d[d] : 1);
            output_sizes_.push_back(size);

            void* buf = nullptr;
            cudaMalloc(&buf, size * sizeof(float));
            gpu_buffers_.push_back(buf);
        }}
    }}

    std::unique_ptr<Logger> logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<size_t> input_sizes_;
    std::vector<size_t> output_sizes_;
    std::vector<void*> gpu_buffers_;
    cudaStream_t stream_ = 0;
}};
'''
    return code


def _gen_main(input_sizes: list, output_size: int, is_multi_input: bool) -> str:
    """生成 main.cpp"""
    total_input = sum(s for _, s in input_sizes)

    if is_multi_input:
        # 多输入: 从多个 .bin 文件读
        input_read = ""
        input_args = ""
        input_push = ""
        for idx, (name, size) in enumerate(input_sizes):
            input_read += f'''    // 输入 {idx}: {name}
    std::vector<float> in{idx}({size});
    {{
        std::ifstream fin{idx}(argv[{idx+2}], std::ios::binary);
        fin{idx}.read(reinterpret_cast<char*>(in{idx}.data()),
                      in{idx}.size() * sizeof(float));
    }}
'''
            input_args += f' argv[{idx+2}]'
            input_push += f'    inputs.push_back(in{idx}.data());\n'

        input_read += '    std::vector<float*> inputs;\n' + input_push
        input_count = len(input_sizes)
        usage = f"<engine.trt> " + " ".join([f"<{n}.bin>" for n, _ in input_sizes])
    else:
        input_read = f'''    std::vector<float> in0({input_sizes[0][1]});
    {{
        std::ifstream fin(argv[2], std::ios::binary);
        fin.read(reinterpret_cast<char*>(in0.data()),
                 in0.size() * sizeof(float));
    }}
    std::vector<float*> inputs = {{in0.data()}};
'''
        input_count = 1
        usage = "<engine.trt> <input.bin>"

    code = f'''/**
 * 推理入口 — 由 DeployX 自动生成
 *
 * 编译:
 *   mkdir build && cd build
 *   cmake .. && make -j$(nproc)
 *
 * 运行:
 *   ./infer {usage}
 */

#include "trt_infer.h"
#include <chrono>

int main(int argc, char* argv[]) {{
    if (argc < {2 + input_count}) {{
        std::cerr << "用法: " << argv[0] << " {usage}" << std::endl;
        return 1;
    }}

    std::cout << "加载 Engine: " << argv[1] << std::endl;
    TrtEngine engine(argv[1]);
    std::cout << "  输入: " << engine.num_inputs() << " 个 tensor" << std::endl;

    // 读输入
{input_read}
    std::vector<float> output({output_size});
    std::vector<float*> outputs = {{output.data()}};

    // 推理
    auto t0 = std::chrono::high_resolution_clock::now();
    engine.infer(inputs, outputs);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto latency_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    std::cout << "推理延迟: " << latency_us / 1000.0 << " ms" << std::endl;

    return 0;
}}
'''
    return code
