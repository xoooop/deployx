"""测试: TRT 算子支持矩阵"""

import pytest
from deployx.analyzer.op_support import (
    TRT_SUPPORTED_OPS,
    check_trt_support,
    is_op_supported,
    get_trt_version_for_op,
)


class TestVersionComparison:
    """版本号比较"""

    def test_same_version(self):
        assert is_op_supported('Conv', '8.6') is True

    def test_higher_trt(self):
        """当前 TRT 高于最低要求 → 支持"""
        assert is_op_supported('Gelu', '10.0') is True   # Gelu needs 8.6

    def test_lower_trt(self):
        """当前 TRT 低于最低要求 → 不支持"""
        # LayerNorm 需要 8.6
        assert is_op_supported('LayerNormalization', '7.0') is False

    def test_complex_version(self):
        """两位小数的版本号"""
        assert is_op_supported('Conv', '8.6.1') is True


class TestTRTSupportedOps:
    """完整性检查"""

    def test_all_entries_have_version(self):
        """每条记录必须有一个版本号"""
        for op, version in TRT_SUPPORTED_OPS.items():
            assert isinstance(version, str), f"{op} 的版本必须是 str"
            assert version != '', f"{op} 的版本不能为空"

    def test_common_ops_present(self):
        """常见算子必须在列表中"""
        common_ops = ['Conv', 'Relu', 'Add', 'Mul', 'Concat', 'Reshape']
        for op in common_ops:
            assert op in TRT_SUPPORTED_OPS, f"{op} 必须在 TRT_SUPPORTED_OPS 中"


class TestBatchCheck:
    """批量算子检查"""

    def test_empty_input(self):
        assert check_trt_support({}) == []

    def test_mixed_support(self):
        ops = {
            'Conv': 42,
            'BatchNormalization': 42,
            'Relu': 42,
            'DeformableConv': 6,          # TRT 不支持
            'NonMaxSuppression': 1,       # TRT 不支持
            'GridSample': 8,              # TRT 8.6+ 支持
        }
        unsupported = check_trt_support(ops)
        assert 'DeformableConv' in unsupported
        assert 'NonMaxSuppression' in unsupported
        # GridSample 在当前的 unsupported 列表里是 "unsupported" → 应该出现
        # 但这个根据 TRT 版本而定，这里不验证
        assert 'Conv' not in unsupported
        assert len(unsupported) >= 2, "至少 DeformableConv 和 NonMaxSuppression"
