"""测试: 模型分析模块"""

import pytest
import torch
from deployx.analyzer.graph_tracer import (
    analyze_model,
    _trace_operators,
    _fallback_op_count,
    _infer_shapes,
    get_param_count,
)
from deployx.analyzer.shape_infer import (
    ShapeTracer,
    find_bottleneck_layers,
    infer_batch_size,
)
from deployx.analyzer.op_support import (
    check_trt_support,
    is_op_supported,
    get_trt_version_for_op,
)


class TestGraphTracer:
    """测试计算图追踪"""

    def test_param_count(self, tiny_cnn):
        """测试参数量统计"""
        count = get_param_count(tiny_cnn)
        assert count > 0
        assert isinstance(count, int)

    def test_fallback_op_count(self, tiny_cnn):
        """测试 fallback 手动统计"""
        ops = _fallback_op_count(tiny_cnn)
        assert 'Conv2d' in ops
        assert 'Linear' in ops
        assert 'ReLU' in ops or 'BatchNorm2d' in ops

    def test_fx_trace(self, tiny_cnn, dummy_input):
        """测试 torch.fx 追踪"""
        from torch.fx import symbolic_trace
        traced = symbolic_trace(tiny_cnn)
        operators = {}
        for node in traced.graph.nodes:
            if node.op in ('call_function', 'call_module', 'call_method'):
                if node.op == 'call_module':
                    module = dict(traced.named_modules()).get(node.target)
                    op_name = type(module).__name__ if module else node.target
                elif node.op == 'call_function':
                    op_name = str(node.target)
                else:
                    op_name = node.target
                operators[op_name] = operators.get(op_name, 0) + 1

        assert len(operators) > 0, "fx trace 必须检测到至少一个算子"

    def test_infer_shapes_tensor_input(self, tiny_cnn, dummy_input):
        """测试 tensor 输入的 shape 推断"""
        input_shape, output_shape, dtype = _infer_shapes(tiny_cnn, dummy_input)

        assert input_shape == (1, 3, 32, 32)
        assert output_shape == (1, 10)
        assert dtype == 'float32'

    def test_detect_dynamic_module(self):
        """测试动态算子检测"""
        from deployx.analyzer.shape_infer import _is_dynamic_module

        assert _is_dynamic_module('NonZero') is True
        assert _is_dynamic_module('Conv2d') is False
        assert _is_dynamic_module('Add') is False


class TestShapeTracer:
    """测试 ShapeTracer"""

    def test_basic_trace(self, tiny_cnn, dummy_input):
        """测试基本 shape 追踪"""
        tracer = ShapeTracer(tiny_cnn)
        tracer.trace(dummy_input)

        shapes = tracer.get_shapes()

        # 检查关键层
        assert len(shapes) > 0, "必须追踪到至少一个 module"
        assert any('fc' in name.lower() for name in shapes), "必须包含 FC 层"

    def test_shape_report_generation(self, tiny_cnn, dummy_input):
        """测试 shape 报告生成"""
        tracer = ShapeTracer(tiny_cnn)
        tracer.trace(dummy_input)

        report = tracer.generate_shape_report()
        assert '# 模型 Shape 报告' in report
        assert '|' in report, "报告必须包含表格"

    def test_bottleneck_finder(self, tiny_cnn, dummy_input):
        """测试找瓶颈层"""
        tracer = ShapeTracer(tiny_cnn)
        tracer.trace(dummy_input)

        shapes = tracer.get_shapes()
        bottlenecks = find_bottleneck_layers(shapes, top_k=3)
        assert len(bottlenecks) <= 3
        assert all(len(b) == 3 for b in bottlenecks), "每条返回 (name, elements, type)"

    def test_batch_size_inference(self, tiny_cnn, dummy_input):
        """测试 batch size 推断"""
        tracer = ShapeTracer(tiny_cnn)
        tracer.trace(dummy_input)

        shapes = tracer.get_shapes()
        batch = infer_batch_size(shapes)
        assert batch == 1

    def test_pointpillars_dict_input(self, pointpillars_dummy, pointpillars_input):
        """测试 PointPillars 风格的 dict 输入"""
        tracer = ShapeTracer(pointpillars_dummy)
        tracer.trace(pointpillars_input)

        shapes = tracer.get_shapes()
        assert len(shapes) > 0

    def test_memory_estimation(self, tiny_cnn, dummy_input):
        """测试显存估算"""
        tracer = ShapeTracer(tiny_cnn)
        tracer.trace(dummy_input)

        total = tracer.get_total_memory()
        peak = tracer.get_peak_memory()

        assert total > 0, "必须有正向的显存估算"
        assert peak > 0


class TestOpSupport:
    """测试 TRT 算子系统支持检查"""

    def test_basic_ops_supported(self):
        """基础算子必须被 TRT 支持"""
        assert is_op_supported('Conv') is True
        assert is_op_supported('Relu') is True
        assert is_op_supported('BatchNormalization') is True
        assert is_op_supported('Add') is True
        assert is_op_supported('MatMul') is True

    def test_unsupported_ops(self):
        """不支持的算子"""
        operators = {'Conv': 5, 'DeformableConv': 2, 'NonMaxSuppression': 1}
        unsupported = check_trt_support(operators)
        assert 'DeformableConv' in unsupported
        assert 'NonMaxSuppression' in unsupported
        assert 'Conv' not in unsupported

    def test_all_supported(self):
        """全部支持的场景"""
        operators = {'Conv': 5, 'Relu': 3, 'Add': 2}
        unsupported = check_trt_support(operators)
        assert unsupported == []

    def test_version_query(self):
        """算子版本查询"""
        assert get_trt_version_for_op('Conv') != 'unknown'
        assert get_trt_version_for_op('NonExistentOp') == 'unknown'
