"""
TRT Custom Plugin 骨架代码生成器

当检测到 TRT 不支持的算子时，自动生成 IPluginV2DynamicExt 的完整骨架。
生成的代码可以直接编译——把 TODO 替换成实际 CUDA kernel 即可。

生成的 Plugin 包含:
    - Plugin 类（IPluginV2DynamicExt 完整实现）
    - PluginCreator（工厂 + 注册）
    - CUDA kernel launch 骨架
    - CMakeLists.txt
    - 单元测试骨架

用法:
    gen = PluginGenerator(op_name="DeformableConv",
                          inputs=[('features', (1,256,200,200)),
                                  ('offset', (1,18,200,200))],
                          outputs=[('output', (1,256,200,200))])
    gen.generate(output_dir="./plugins/deformable_conv/")

参考:
    - TensorRT Developer Guide: Adding Custom Layers
    - 你之前写的 scatter.cu / nms_3d.cu 就是这个 Plugin 的子集
"""

import os
from datetime import datetime
from typing import List, Tuple, Optional, Dict


class PluginGenerator:
    """
    TRT Custom Plugin 生成器

    参数:
        op_name:      算子名（如 'DeformableConv', 'MyScatter'）
        inputs:       输入列表 [(name, shape_tuple), ...]
        outputs:      输出列表 [(name, shape_tuple), ...]
        workspace_mb: workspace 预估大小 (MB)，默认 0
        author:       作者名
    """

    def __init__(
        self,
        op_name: str,
        inputs: List[Tuple[str, tuple]],
        outputs: List[Tuple[str, tuple]],
        workspace_mb: int = 0,
        author: str = "DeployX",
    ):
        self.op_name = op_name
        self.inputs = inputs
        self.outputs = outputs
        self.workspace_mb = workspace_mb
        self.author = author

        # 派生命名
        self.class_name = f"{op_name}Plugin"
        self.creator_name = f"{op_name}PluginCreator"
        self.namespace = op_name.lower()
        self.plugin_type = op_name
        self.plugin_version = "1"

    def generate(self, output_dir: str) -> List[str]:
        """
        生成所有文件到 output_dir

        返回: 生成的文件路径列表
        """
        os.makedirs(output_dir, exist_ok=True)

        files = []
        files.append(self._write_header(output_dir))
        files.append(self._write_impl(output_dir))
        files.append(self._write_cmake(output_dir))
        files.append(self._write_test(output_dir))

        return files

    # ─── 文件生成 ──────────────────────────────────

    def _write_header(self, dir: str) -> str:
        path = os.path.join(dir, f"{self.op_name.lower()}_plugin.h")
        content = f'''/**
 * {self.class_name} — TensorRT Custom Plugin
 *
 * 算子: {self.op_name}
 * 输入: {self.inputs}
 * 输出: {self.outputs}
 * 作者: {self.author}
 * 生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
 * 生成工具: DeployX Plugin Generator
 */

#pragma once

#include <cuda_runtime.h>
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <vector>
#include <string>
#include <cstring>

namespace {self.namespace} {{

class {self.class_name} : public nvinfer1::IPluginV2DynamicExt {{
public:
    // ── 构造 / 析构 ──────────────────────────
    {self.class_name}() = default;

    {self.class_name}(const void* data, size_t length);

    ~{self.class_name}() override = default;

    // ── IPluginV2 基础接口 ────────────────────
    int getNbOutputs() const noexcept override {{ return {len(self.outputs)}; }}

    nvinfer1::DimsExprs getOutputDimensions(
        int index,
        const nvinfer1::DimsExprs* inputs,
        int nbInputDims,
        nvinfer1::IExprBuilder& exprBuilder) noexcept override;

    int initialize() noexcept override {{ return 0; }}
    void terminate() noexcept override {{}}

    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs,
        int nbInputs,
        const nvinfer1::PluginTensorDesc* outputs,
        int nbOutputs) const noexcept override;

    // ── 执行 ──────────────────────────────────
    int enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc,
        const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs,
        void* const* outputs,
        void* workspace,
        cudaStream_t stream) noexcept override;

    // ── 数据类型支持 ──────────────────────────
    bool supportsFormatCombination(
        int pos,
        const nvinfer1::PluginTensorDesc* inOut,
        int nbInputs,
        int nbOutputs) noexcept override;

    nvinfer1::DataType getOutputDataType(
        int index,
        const nvinfer1::DataType* inputTypes,
        int nbInputs) const noexcept override;

    // ── 序列化 ────────────────────────────────
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;

    // ── 生命周期 ──────────────────────────────
    IPluginV2DynamicExt* clone() const noexcept override;
    void destroy() noexcept override {{ delete this; }}
    const char* getPluginType() const noexcept override {{ return "{self.plugin_type}"; }}
    const char* getPluginVersion() const noexcept override {{ return "{self.plugin_version}"; }}
    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* in,
        int nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out,
        int nbOutputs) noexcept override;

private:
    // TODO: 添加你的算子参数（会在 serialize/deserialize 中保存/加载）
    // 例如: int kernel_size_;
    //       int stride_;
    //       float alpha_;
}};

}}  // namespace {self.namespace}
'''
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return path

    def _write_impl(self, dir: str) -> str:
        path = os.path.join(dir, f"{self.op_name.lower()}_plugin.cu")
        content = f'''/**
 * {self.class_name} — CUDA 实现
 *
 * 生成工具: DeployX Plugin Generator
 * 你需要替换下面所有的 "TODO" 标记。
 */

#include "{self.op_name.lower()}_plugin.h"
#include <cstdio>
#include <cassert>
#include <algorithm>

namespace {self.namespace} {{

// ═══════════════════════════════════════════════════════════════
// TODO: 在这里写你的 CUDA kernel
// ═══════════════════════════════════════════════════════════════

/**
 * TODO: 替换为你的 CUDA kernel
 *
 * 参考你之前写的 scatter.cu 和 voxelize.cu 的模式:
 *   1. grid-stride loop: for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < N; i += ...)
 *   2. 用 __restrict__ 承诺指针不重叠
 *   3. 尽量 coalesced 访问
 *   4. warp shuffle 做 reduce（如果需要）
 */
__global__
void {self.op_name.lower()}_kernel(
    // TODO: 填写你的 kernel 参数
    // 例如:
    //     const float* __restrict__ input,
    //     float* __restrict__ output,
    //     int batch_size,
    //     int channels,
    //     int height,
    //     int width
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // TODO: grid-stride loop 或直接 return
    //
    // 例:
    // if (idx >= N) return;
    // output[idx] = some_operation(input[idx]);
}}

// ═══════════════════════════════════════════════════════════════
// CUDA kernel launch helper
// ═══════════════════════════════════════════════════════════════

/**
 * TODO: 实现你的 kernel launch 函数
 *
 * 返回 cudaError_t 方便调试
 */
cudaError_t {self.op_name.lower()}_launch(
    // TODO: 填写参数
    cudaStream_t stream
) {{
    // TODO: 计算 grid / block 维度
    int block_size = 256;
    int grid_size = 1;  // TODO: (N + block_size - 1) / block_size

    {self.op_name.lower()}_kernel<<<grid_size, block_size, 0, stream>>>(
        // TODO: 传入参数
    );

    return cudaGetLastError();
}}

// ═══════════════════════════════════════════════════════════════
// IPluginV2DynamicExt 接口实现
// ═══════════════════════════════════════════════════════════════

{self.class_name}::{self.class_name}(const void* data, size_t length) {{
    // 从序列化数据反序列化
    const char* d = static_cast<const char*>(data);
    // TODO: 读取你的参数
    // 例如:
    //     kernel_size_ = readFromBuffer<int>(d);
    //     stride_ = readFromBuffer<int>(d);
    (void)d;  // 消除未使用警告——替换 TODO 后删掉这行
}}

nvinfer1::DimsExprs {self.class_name}::getOutputDimensions(
    int index,
    const nvinfer1::DimsExprs* inputs,
    int nbInputDims,
    nvinfer1::IExprBuilder& exprBuilder) noexcept
{{
    // TODO: 根据输入维度计算输出维度
    // 例: 输出和输入同 shape
    nvinfer1::DimsExprs output;
    output.nbDims = inputs[0].nbDims;
    for (int i = 0; i < inputs[0].nbDims; ++i) {{
        output.d[i] = inputs[0].d[i];
    }}
    return output;
}}

size_t {self.class_name}::getWorkspaceSize(
    const nvinfer1::PluginTensorDesc* inputs,
    int nbInputs,
    const nvinfer1::PluginTensorDesc* outputs,
    int nbOutputs) const noexcept
{{
    // TODO: 返回临时显存大小（字节）
    // 如果不需要临时空间，返回 0
    return {self.workspace_mb * 1024 * 1024};
}}

int {self.class_name}::enqueue(
    const nvinfer1::PluginTensorDesc* inputDesc,
    const nvinfer1::PluginTensorDesc* outputDesc,
    const void* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream) noexcept
{{
    // TODO: 调用你的 CUDA kernel
    //
    // 例:
    //     const float* in = static_cast<const float*>(inputs[0]);
    //     float* out = static_cast<float*>(outputs[0]);
    //     return {self.op_name.lower()}_launch(in, out, stream);

    // 替换下面这行 TODO 为实际的 kernel launch
    (void)inputDesc; (void)outputDesc; (void)inputs; (void)outputs;
    (void)workspace; (void)stream;
    return 0;  // cudaError_t: 0 = success
}}

bool {self.class_name}::supportsFormatCombination(
    int pos,
    const nvinfer1::PluginTensorDesc* inOut,
    int nbInputs,
    int nbOutputs) noexcept
{{
    // TODO: 声明支持的数据类型组合
    // 当前默认: 所有 tensor 都是 FP32 + LINEAR (NCHW) 格式
    const nvinfer1::PluginTensorDesc& desc = inOut[pos];
    return desc.type == nvinfer1::DataType::kFLOAT
        && desc.format == nvinfer1::TensorFormat::kLINEAR;
}}

nvinfer1::DataType {self.class_name}::getOutputDataType(
    int index,
    const nvinfer1::DataType* inputTypes,
    int nbInputs) const noexcept
{{
    // 输出类型 = 输入类型（最常见的模式）
    return inputTypes[0];
}}

size_t {self.class_name}::getSerializationSize() const noexcept {{
    // TODO: 返回序列化所需的字节数
    // 每个参数用 sizeof(int) 或 sizeof(float)
    return 0;  // TODO: 替换为实际大小
}}

void {self.class_name}::serialize(void* buffer) const noexcept {{
    // TODO: 将参数写入 buffer
    // 例如:
    //     char* d = static_cast<char*>(buffer);
    //     writeToBuffer(d, kernel_size_);
    //     writeToBuffer(d, stride_);
    (void)buffer;
}}

IPluginV2DynamicExt* {self.class_name}::clone() const noexcept {{
    auto* plugin = new {self.class_name}();
    // TODO: 拷贝你的参数
    //     plugin->kernel_size_ = this->kernel_size_;
    //     plugin->stride_ = this->stride_;
    return plugin;
}}

void {self.class_name}::configurePlugin(
    const nvinfer1::DynamicPluginTensorDesc* in,
    int nbInputs,
    const nvinfer1::DynamicPluginTensorDesc* out,
    int nbOutputs) noexcept
{{
    // 通常不需要做什么，输入输出维度已经在 getOutputDimensions 中处理
    (void)in; (void)nbInputs; (void)out; (void)nbOutputs;
}}

}}  // namespace {self.namespace}

// ═══════════════════════════════════════════════════════════════
// Plugin Creator（工厂 + 注册）
// ═══════════════════════════════════════════════════════════════

class {self.creator_name} : public nvinfer1::IPluginCreator {{
public:
    {self.creator_name}() {{
        // 定义 Plugin 的参数（可选——如果你的 Plugin 有构造参数）
        mPluginAttributes.clear();
        // 例:
        //     mPluginAttributes.emplace_back(
        //         nvinfer1::PluginField("kernel_size", nullptr,
        //                               nvinfer1::PluginFieldType::kINT32, 1));
    }}

    const char* getPluginName() const noexcept override {{
        return "{self.plugin_type}";
    }}
    const char* getPluginVersion() const noexcept override {{
        return "{self.plugin_version}";
    }}
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {{
        return &mFieldCollection;
    }}

    IPluginV2* createPlugin(
        const char* name,
        const nvinfer1::PluginFieldCollection* fc) noexcept override
    {{
        // TODO: 从 fc 中读取构造参数
        return new {self.namespace}::{self.class_name}();
    }}

    IPluginV2* deserializePlugin(
        const char* name,
        const void* serialData,
        size_t serialLength) noexcept override
    {{
        return new {self.namespace}::{self.class_name}(serialData, serialLength);
    }}

    void setPluginNamespace(const char* libNamespace) noexcept override {{
        mNamespace = libNamespace;
    }}
    const char* getPluginNamespace() const noexcept override {{
        return mNamespace.c_str();
    }}

private:
    std::string mNamespace;
    std::vector<nvinfer1::PluginField> mPluginAttributes;
    nvinfer1::PluginFieldCollection mFieldCollection{{
        static_cast<int>(mPluginAttributes.size()), mPluginAttributes.data()
    }};
}};

// 全局注册 — TRT 加载 .so 时自动调用
REGISTER_TENSORRT_PLUGIN({self.creator_name});
'''
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return path

    def _write_cmake(self, dir: str) -> str:
        path = os.path.join(dir, "CMakeLists.txt")
        name = self.op_name.lower()
        content = f'''# CMakeLists.txt — {self.class_name} Plugin
# 生成工具: DeployX Plugin Generator

cmake_minimum_required(VERSION 3.18)
project({name}_plugin LANGUAGES CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_FLAGS "${{CMAKE_CUDA_FLAGS}} -arch=sm_86 --use_fast_math -O3")

# ---- 查找 TensorRT ----
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${{TENSORRT_DIR}}/include
          /usr/include/x86_64-linux-gnu
          /usr/local/TensorRT/include)
find_library(TENSORRT_LIBRARY nvinfer
    HINTS ${{TENSORRT_DIR}}/lib
          /usr/lib/x86_64-linux-gnu
          /usr/local/TensorRT/lib)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR "未找到 TensorRT! 请设置 -DTENSORRT_DIR=/path/to/TensorRT")
endif()

# ---- Plugin 共享库 ----
add_library({name}_plugin SHARED
    {name}_plugin.cu
)
target_include_directories({name}_plugin PRIVATE
    ${{TENSORRT_INCLUDE_DIR}}
    ${{CMAKE_CURRENT_SOURCE_DIR}}
)
target_link_libraries({name}_plugin
    ${{TENSORRT_LIBRARY}}
    cudart
)

# ---- Python 测试 ----
# 编译: cmake -B build && cmake --build build
# 测试: python test_{name}_plugin.py
'''
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return path

    def _write_test(self, dir: str) -> str:
        path = os.path.join(dir, f"test_{self.op_name.lower()}_plugin.py")
        content = f'''"""
{self.op_name} Plugin 单元测试

用法:
    # 1. 编译 plugin
    cmake -B build && cmake --build build

    # 2. 运行测试
    python test_{self.op_name.lower()}_plugin.py

依赖: torch, tensorrt, numpy
"""

import numpy as np
import ctypes
import torch
import tensorrt as trt
import os
import sys

PLUGIN_SO = "./build/lib{self.op_name.lower()}_plugin.so"


def test_plugin_registered():
    """测试 Plugin 是否被 TRT 识别"""
    trt.init_libnvinfer_plugins(trt.Logger.WARNING, "")

    # 加载 plugin .so
    if os.path.exists(PLUGIN_SO):
        ctypes.cdll.LoadLibrary(PLUGIN_SO)
        print(f"✅ 加载: {{PLUGIN_SO}}")
    else:
        print(f"⚠️  未找到 {{PLUGIN_SO}}, 请先编译: cmake -B build && cmake --build build")
        return

    # 检查 plugin registry
    registry = trt.get_plugin_registry()
    creator = registry.get_plugin_creator("{self.op_name}", "{self.plugin_version}")
    if creator is not None:
        print(f"✅ Plugin 已注册: {{creator.get_plugin_name()}} v{{creator.get_plugin_version()}}")
    else:
        print(f"❌ Plugin 未找到! 检查 REGISTER_TENSORRT_PLUGIN 宏")


def test_plugin_serialize():
    """测试序列化/反序列化"""
    import numpy as np

    trt.init_libnvinfer_plugins(trt.Logger.WARNING, "")
    if os.path.exists(PLUGIN_SO):
        ctypes.cdll.LoadLibrary(PLUGIN_SO)

    registry = trt.get_plugin_registry()
    creator = registry.get_plugin_creator("{self.op_name}", "{self.plugin_version}")
    if creator is None:
        print("❌ 跳过: Plugin 未注册")
        return

    # 创建 plugin
    plugin = creator.create_plugin("{self.op_name}", trt.PluginFieldCollection([]))
    data = plugin.serialize()
    print(f"✅ 序列化: {{len(data)}} bytes")

    # 反序列化
    plugin2 = creator.deserialize_plugin("{self.op_name}", data)
    print(f"✅ 反序列化成功")


if __name__ == "__main__":
    print(f"Testing {self.op_name} Plugin...\\n")
    test_plugin_registered()
    print()
    test_plugin_serialize()
'''
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return path


# ─── 工具函数 ──────────────────────────────────

def generate_plugin_for_unsupported_ops(
    unsupported_ops: List[str],
    model_info: dict,
    output_dir: str,
) -> List[str]:
    """
    为所有不支持的算子批量生成 Plugin 骨架

    参数:
        unsupported_ops: 算子名列表（来自 check_trt_support）
        model_info:      模型信息（用于推断输入输出 shape）
        output_dir:      输出根目录

    返回:
        生成的目录列表
    """
    all_files = []
    for op_name in unsupported_ops:
        # 从模型信息推断输入输出（简化版）
        inputs = [("input", (1, 256, 200, 200))]   # 默认 placeholder
        outputs = [("output", (1, 256, 200, 200))]  # 默认 placeholder

        gen = PluginGenerator(op_name=op_name, inputs=inputs, outputs=outputs)
        plugin_dir = os.path.join(output_dir, op_name.lower())
        files = gen.generate(plugin_dir)
        all_files.extend(files)

    return all_files
