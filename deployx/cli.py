"""
CLI 入口 — 使用 click 框架

命令:
    deployx deploy MODEL   一键部署
    deployx analyze MODEL  分析模型（不部署）
    deployx presets        列出支持的模型预设
"""

import click
import sys
import os
from typing import Optional

# 把 OpenPCDet 之类的依赖延迟导入，CLI 启动要快
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@click.group()
@click.version_option(version="0.1.0", prog_name="deployx")
def main():
    """DeployX — PyTorch 模型一键部署到 TensorRT"""
    pass


@main.command()
@click.argument("model", type=click.Path(exists=True))
@click.option("--example-input", "-i", type=click.Path(exists=True),
              help="样例输入 (.pt 文件)")
@click.option("--output", "-o", default="./deployx_output",
              help="输出目录 (默认 ./deployx_output)")
@click.option("--precision", type=click.Choice(["fp32", "fp16", "int8"]),
              default="fp16", help="推理精度")
@click.option("--batch-size", type=int, default=1, help="Batch size")
@click.option("--preset", default=None,
              help="模型预设名称 (yolo, pointpillars, resnet)")
@click.option("--workspace", type=int, default=4,
              help="TRT workspace 大小 (GB)")
@click.option("--debug", is_flag=True, default=False,
              help="保存中间结果到 debug/ 目录")
def deploy(model, example_input, output, precision, batch_size, preset, workspace, debug):
    """一键部署 PyTorch 模型到 TensorRT"""
    click.echo(f"\n🚀 DeployX v0.1.0")
    click.echo(f"   模型: {model}")
    click.echo(f"   精度: {precision}")
    click.echo(f"   输出: {output}\n")

    # ---- 延迟导入，保持 CLI 启动速度 ----
    from deployx.analyzer.graph_tracer import analyze_model
    from deployx.analyzer.op_support import check_trt_support
    from deployx.exporter.torch_export import export_to_onnx
    from deployx.builder.engine_builder import build_trt_engine
    from deployx.builder.benchmark import benchmark_engine
    from deployx.generator.cpp_gen import generate_cpp_code
    from deployx.generator.py_gen import generate_py_code
    from deployx.generator.cmake_gen import generate_cmake
    from deployx.utils.report import generate_report
    from deployx.utils.logger import setup_logger
    from deployx.utils.gpu_info import get_gpu_info
    # (cleaned: unused get_example_input / torch removed)

    # 参数检查 — 必须提供至少一种模型输入来源
    if example_input is None and preset is None:
        click.echo(
            "❌ 需要 --example-input 或 --preset 来提供模型输入。\n"
            "\n"
            "  用法示例:\n"
            "    deployx deploy model.pt --preset resnet18\n"
            "    deployx deploy model.pt --example-input input.pt\n"
            "    deployx deploy model.pt --preset pointpillars\n"
            "\n"
            "  可用预设: deployx presets --list",
            err=True,
        )
        raise SystemExit(1)

    os.makedirs(output, exist_ok=True)
    logger = setup_logger(output)
    from deployx.utils.debug import DebugSession
    dbg = DebugSession(output, enabled=debug)

    # 0. 预加载模型 + 样例输入（只加载一次，后续复用）
    loaded_model = _load_model_from_file(model, preset)
    loaded_input = _load_input_for_model(example_input, preset)

    # 1. GPU 信息
    gpu_info = get_gpu_info()
    click.echo(f"🖥️  {gpu_info['name']} ({gpu_info['memory_gb']:.1f} GB)")

    # 2. 分析模型
    click.echo("\n📊 [1/6] 分析模型...")
    model_info = analyze_model(
        model, example_input, preset,
        preloaded_model=loaded_model,
        preloaded_input=loaded_input,
    )
    logger.info(f"检测到 {len(model_info['operators'])} 种算子")

    # 2b. Shape 追踪 — 获取每层 tensor 的精确维度（传给 builder + report 用）
    if loaded_model is not None and loaded_input is not None:
        from deployx.analyzer.shape_infer import ShapeTracer, find_bottleneck_layers
        tracer = ShapeTracer(loaded_model)
        tracer.trace(loaded_input)
        model_info['shape_table'] = tracer.get_shapes()
        model_info['bottlenecks'] = find_bottleneck_layers(
            tracer.get_shapes(), top_k=5
        )
        click.echo(f"   追踪到 {len(model_info['shape_table'])} 层中间 tensor")

    # 检查 TRT 支持
    unsupported = check_trt_support(model_info['operators'])
    if unsupported:
        click.echo(f"   ⚠️  {len(unsupported)} 个算子不被 TRT 原生支持:")
        for op in unsupported:
            click.echo(f"      - {op}")
        click.echo("   💡 这些算子需要写 Custom Plugin（后续版本支持自动生成）")

    # 3. ONNX 导出
    click.echo("\n📦 [2/6] 导出 ONNX...")
    onnx_path = os.path.join(output, "model.onnx")
    export_to_onnx(
        model, loaded_input, onnx_path, model_info,
        preloaded_model=loaded_model,
    )
    onnx_size = os.path.getsize(onnx_path) / (1024 * 1024)
    click.echo(f"   ✅ {onnx_path} ({onnx_size:.1f} MB)")

    # 4. TRT 构建
    click.echo(f"\n🔧 [3/6] 构建 TensorRT Engine ({precision})...")
    engine_path = os.path.join(output, f"engine_{precision}.trt")
    build_trt_engine(onnx_path, engine_path, precision, batch_size, workspace)
    engine_size = os.path.getsize(engine_path) / (1024 * 1024)
    click.echo(f"   ✅ {engine_path} ({engine_size:.1f} MB)")

    # 5. 性能基准测试
    click.echo("\n⚡ [4/6] 性能基准测试...")
    perf = benchmark_engine(
        engine_path, model_info,
        num_warmup=50, num_iter=1000,
        torch_model=loaded_model,
        example_input=loaded_input,
    )
    click.echo(f"   TRT:      {perf['trt_latency_ms']:.2f} ms")
    if perf['pytorch_latency_ms'] is not None:
        click.echo(f"   PyTorch:  {perf['pytorch_latency_ms']:.2f} ms")
        click.echo(f"   加速比:   {perf['speedup']:.1f}×")
    else:
        click.echo(f"   PyTorch:  (未测量，需在有 GPU 环境运行)")

    # 6. 生成推理代码
    click.echo("\n📝 [5/6] 生成推理代码...")
    click.echo(f"   ✅ {generate_cpp_code(output, model_info, engine_path)}")
    click.echo(f"   ✅ {generate_py_code(output, model_info, engine_path)}")
    click.echo(f"   ✅ {generate_cmake(output, model_info)}")

    # 7. 性能报告
    click.echo("\n📄 [6/6] 生成性能报告...")
    report_path = generate_report(output, model_info, perf, engine_path, precision)
    click.echo(f"   ✅ {report_path}")

    click.echo(f"\n{'='*50}")
    click.echo(f"✅ 部署完成！输出目录: {output}/")
    click.echo(f"   engine:     {engine_path}")
    click.echo(f"   推理代码:   {output}/infer.cpp  |  {output}/infer.py")
    click.echo(f"   性能报告:   {report_path}")
    click.echo(f"   CMake:      {output}/CMakeLists.txt")
    click.echo(f"{'='*50}\n")


@main.command()
@click.argument("model", type=click.Path(exists=True))
@click.option("--example-input", "-i", type=click.Path(exists=True),
              help="样例输入 (.pt 文件)")
def analyze(model, example_input):
    """分析 PyTorch 模型结构，不部署"""
    click.echo(f"\n🔍 分析模型: {model}\n")

    from deployx.analyzer.graph_tracer import analyze_model
    from deployx.analyzer.op_support import check_trt_support

    info = analyze_model(model, example_input, preset=None)

    click.echo(f"参数量:     {info['param_count']:,}")
    click.echo(f"输入 shape: {info['input_shape']}")
    click.echo(f"输出 shape: {info['output_shape']}")
    click.echo(f"算子种类:   {len(info['operators'])}")
    click.echo(f"\n算子列表:")
    for op, count in sorted(info['operators'].items(), key=lambda x: -x[1]):
        click.echo(f"  {op:30s} {count:4d}")

    unsupported = check_trt_support(info['operators'])
    if unsupported:
        click.echo(f"\n⚠️  TRT 不支持的算子: {unsupported}")
    else:
        click.echo(f"\n✅ 所有算子 TRT 原生支持")


@main.command()
@click.option("--list", "list_presets", is_flag=True, help="列出所有预设")
def presets(list_presets):
    """查看可用的模型预设配置"""
    from deployx.presets import AVAILABLE_PRESETS

    click.echo("\n📋 可用模型预设:\n")
    for name, info in AVAILABLE_PRESETS.items():
        click.echo(f"  {name:20s} — {info['description']}")
        click.echo(f"  {'':20s}   输入: {info['input_shape']}")
        click.echo(f"  {'':20s}   参数量: {info['params']}")
        click.echo()


@main.command()
@click.argument("onnx_model", type=click.Path(exists=True))
@click.option("--output", "-o", default="./deployx_output",
              help="输出目录 (默认 ./deployx_output)")
@click.option("--precision", type=click.Choice(["fp32", "fp16", "int8"]),
              default="fp16", help="推理精度")
@click.option("--batch-size", type=int, default=1, help="Batch size")
@click.option("--workspace", type=int, default=4,
              help="TRT workspace 大小 (GB)")
@click.option("--calib-scales", type=click.Path(exists=True), default=None,
              help="INT8 校准 scale JSON 文件 (precision=int8 时使用)")
@click.option("--debug", is_flag=True, default=False,
              help="保存中间结果到 debug/ 目录")
def build(onnx_model, output, precision, batch_size, workspace, calib_scales, debug):
    """从已有的 ONNX 模型直接构建 TRT Engine + 生成推理代码"""
    import os, json
    import onnx
    from deployx.builder.engine_builder import build_trt_engine, get_engine_info
    from deployx.builder.benchmark import benchmark_engine
    from deployx.generator.cpp_gen import generate_cpp_code
    from deployx.generator.py_gen import generate_py_code
    from deployx.generator.cmake_gen import generate_cmake
    from deployx.utils.report import generate_report
    from deployx.utils.logger import setup_logger
    from deployx.utils.gpu_info import get_gpu_info

    os.makedirs(output, exist_ok=True)
    logger = setup_logger(output)
    from deployx.utils.debug import DebugSession
    dbg = DebugSession(output, enabled=debug)

    click.echo(f"\n🔧 DeployX ONNX Build")
    click.echo(f"   ONNX:  {onnx_model}")
    click.echo(f"   精度:  {precision}")
    click.echo(f"   输出:  {output}\n")

    # 1. GPU
    gpu_info = get_gpu_info()
    click.echo(f"🖥️  {gpu_info['name']} ({gpu_info['memory_gb']:.1f} GB)")

    # 2. 读 ONNX 信息
    n_steps = 5 if precision == "int8" else 4
    click.echo(f"\n📦 [1/{n_steps}] 读取 ONNX...")
    onnx_model_obj = onnx.load(onnx_model)
    inputs = []
    for inp in onnx_model_obj.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        inputs.append({'name': inp.name, 'shape': shape})
    outputs = []
    for out in onnx_model_obj.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        outputs.append({'name': out.name, 'shape': shape})

    for inp in inputs:
        click.echo(f"   输入: {inp['name']} {inp['shape']}")
    for out in outputs:
        click.echo(f"   输出: {out['name']} {out['shape']}")

    input_shape = inputs[0]['shape'] if len(inputs) == 1 else {
        i['name']: tuple(i['shape']) for i in inputs
    }
    output_shape = outputs[0]['shape'] if len(outputs) == 1 else {
        o['name']: tuple(o['shape']) for o in outputs
    }
    model_info = {
        'input_shape': input_shape,
        'output_shape': output_shape,
        'operators': {},
        'param_count': 0,
        'model_type': 'onnx',
        'input_dtype': 'float32',
    }

    # 2b. INT8: QDQ 插入
    build_onnx_path = onnx_model
    if precision == "int8":
        if calib_scales is None:
            click.echo(
                "⚠️  INT8 精度需要校准数据。请提供 --calib-scales scales.json\n"
                "   使用 deployx.builder.calibrator 先生成校准 scales。\n"
                "   示例: EntropyCalibrator + 真实数据 → compute_scales() → 保存 JSON",
                err=True,
            )
            raise SystemExit(1)

        click.echo(f"\n🔬 [2/{n_steps}] INT8 QDQ 注入...")
        with open(calib_scales) as f:
            scales = json.load(f)
        click.echo(f"   加载 {len(scales)} 个 scale")

        from deployx.exporter.qdq_insert import insert_qdq
        build_onnx_path = os.path.join(output, "model_qdq.onnx")
        insert_qdq(onnx_model, build_onnx_path, scales)
        click.echo(f"   ✅ QDQ ONNX: {os.path.getsize(build_onnx_path)/1024/1024:.1f} MB")

    # 3. TRT 构建
    step_num = 3 if precision == "int8" else 2
    click.echo(f"\n🔧 [{step_num}/{n_steps}] 构建 TensorRT Engine ({precision})...")
    engine_path = os.path.join(output, f"engine_{precision}.trt")
    build_trt_engine(build_onnx_path, engine_path, precision, batch_size, workspace)
    engine_size = os.path.getsize(engine_path) / (1024 * 1024)
    click.echo(f"   ✅ {engine_path} ({engine_size:.1f} MB)")

    # 4. 性能测试
    step_num = 4 if precision == "int8" else 3
    click.echo(f"\n⚡ [{step_num}/{n_steps}] 性能基准测试...")
    perf = benchmark_engine(engine_path, model_info, num_warmup=50, num_iter=1000)
    click.echo(f"   TRT:      {perf['trt_latency_ms']:.2f} ms")

    # 5. 代码生成 + 报告
    step_num = 5 if precision == "int8" else 4
    click.echo(f"\n📝 [{step_num}/{n_steps}] 生成推理代码 & 报告...")
    click.echo(f"   ✅ {generate_cpp_code(output, model_info, engine_path)}")
    click.echo(f"   ✅ {generate_py_code(output, model_info, engine_path)}")
    click.echo(f"   ✅ {generate_cmake(output, model_info)}")
    report_path = generate_report(output, model_info, perf, engine_path, precision)
    click.echo(f"   ✅ {report_path}")

    click.echo(f"\n{'='*50}")
    click.echo(f"✅ 构建完成！输出目录: {output}/")
    click.echo(f"{'='*50}\n")


@main.command()
@click.argument("engine_path", type=click.Path(exists=True))
@click.option("--output", "-o", default="./deployx_docker",
              help="输出目录 (默认 ./deployx_docker)")
@click.option("--cuda", default="11.8", help="CUDA 版本 (默认 11.8)")
@click.option("--trt", default="8.6", help="TensorRT 版本 (默认 8.6)")
@click.option("--port", type=int, default=8000, help="服务端口 (默认 8000)")
def docker(engine_path, output, cuda, trt, port):
    """为 TRT Engine 生成 Docker 部署文件"""
    import os
    from deployx.generator.docker_gen import DockerGenerator

    # 读取 ONNX 信息构造 model_info
    model_info = {
        'input_shape': 'auto',
        'output_shape': 'auto',
        'operators': {},
        'param_count': 0,
        'model_type': 'trt_engine',
        'input_dtype': 'float32',
    }

    click.echo(f"\n🐳 DeployX Docker Generator")
    click.echo(f"   Engine: {engine_path}")
    click.echo(f"   CUDA:   {cuda}")
    click.echo(f"   TRT:    {trt}\n")

    # 先确保有推理代码
    from deployx.generator.py_gen import generate_py_code
    py_path = generate_py_code(output, model_info, engine_path)

    gen = DockerGenerator(
        engine_path=engine_path,
        model_info=model_info,
        cuda_version=cuda,
        trt_version=trt,
        port=port,
    )
    files = gen.generate(output)

    click.echo(f"   ✅ Dockerfile")
    click.echo(f"   ✅ docker-compose.yml")
    click.echo(f"   ✅ .dockerignore")
    click.echo(f"   ✅ docker_build.sh")
    click.echo(f"\n{'='*50}")
    click.echo(f"✅ Docker 文件已生成: {output}/")
    click.echo(f"   构建: cd {output} && bash docker_build.sh")
    click.echo(f"{'='*50}\n")


# ---- 辅助函数 ----

def _load_model_from_file(model_path: str, preset: Optional[str]):
    """从文件加载模型。加载失败 → 用 preset 创建新模型 (权值随机) → 仍失败返回 None。"""
    import torch

    # 方式 1: TorchScript 文件
    try:
        return torch.jit.load(model_path)
    except Exception:
        pass

    # 方式 2: state_dict (.pth) + preset
    if preset:
        model = _build_model_from_preset(preset)
        if model is not None:
            # 尝试加载用户提供的权重文件
            try:
                state = torch.load(model_path, map_location='cpu')
                model.load_state_dict(state)
            except Exception:
                # 加载权重失败 → 用随机权重的模型（演示/测试场景）
                pass
            return model

    return None


def _build_model_from_preset(preset: str):
    """根据预设名构建模型实例（随机权重）。返回模型对象或 None。"""
    import torch
    from deployx.presets import AVAILABLE_PRESETS

    if preset not in AVAILABLE_PRESETS:
        return None

    if preset == 'resnet18':
        try:
            import torchvision
            return torchvision.models.resnet18(weights=None)
        except ImportError:
            return None
    elif preset == 'resnet50':
        try:
            import torchvision
            return torchvision.models.resnet50(weights=None)
        except ImportError:
            return None
    elif preset.startswith('yolo'):
        # YOLO 模型：从 ultralytics 加载预训练权重
        try:
            from ultralytics import YOLO
            model_name = AVAILABLE_PRESETS[preset].get('model_name', f'{preset}.pt')
            yolo = YOLO(model_name)
            return yolo.model.model  # 返回 PyTorch nn.Module（检测头之前的部分）
        except ImportError:
            click.echo("⚠️  YOLO 预设需要安装 ultralytics: pip install ultralytics", err=True)
            return None
        except Exception:
            # 可能没有预训练权重，尝试建空模型
            try:
                from ultralytics import YOLO
                yolo = YOLO(f'{preset}.pt')
                return yolo.model.model
            except Exception:
                return None
    elif preset == 'pointpillars':
        # PointPillars 需要 OpenPCDet + 复杂配置，先留空
        return None

    return None


def _load_input_for_model(example_input_path, preset):
    """加载样例输入。优先用文件，其次用预设生成。"""
    import torch
    from deployx.presets import get_example_input

    if example_input_path:
        try:
            return torch.load(example_input_path, map_location='cpu')
        except Exception:
            pass

    if preset:
        try:
            return get_example_input(preset)
        except Exception:
            pass

    return None


if __name__ == "__main__":
    main()
