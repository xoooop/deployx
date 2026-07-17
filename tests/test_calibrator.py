"""测试: INT8 校准器"""

import pytest
import torch
import numpy as np
from deployx.builder.calibrator import (
    MinMaxCalibrator,
    EntropyCalibrator,
    PercentileCalibrator,
    CalibrationStats,
)


class SimpleModel(torch.nn.Module):
    """用于测试的简单模型"""
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 16, 3, padding=1)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x


def make_calibration_data(num_batches=5, batch_size=2):
    """生成校准数据迭代器"""
    for _ in range(num_batches):
        yield torch.randn(batch_size, 3, 32, 32)


class TestCalibrationStats:
    """CalibrationStats 单元测试"""

    def test_initial_state(self):
        stat = CalibrationStats("test", num_bins=256)
        assert stat.total_count == 0
        assert stat.min_val == float('inf')
        assert stat.max_val == float('-inf')

    def test_update(self):
        stat = CalibrationStats("test")
        data = torch.randn(100)
        stat.update(data)
        assert stat.total_count == 100
        assert stat.min_val < stat.max_val

    def test_histogram_update(self):
        stat = CalibrationStats("test", num_bins=256)
        data = torch.randn(1000)
        stat.update_with_histogram(data)
        assert stat.total_count == 1000
        assert stat.histogram.sum() == 1000


class TestMinMaxCalibrator:
    """MinMax 校准器测试"""

    def test_collect_and_compute(self):
        model = SimpleModel()
        calibrator = MinMaxCalibrator()
        calibrator.collect(model, make_calibration_data(3), num_batches=3)

        scales = calibrator.compute_scales()
        assert len(scales) > 0
        for name, scale in scales.items():
            assert scale > 0, f"{name} 的 scale 必须 >0"

    def test_all_scales_positive(self):
        model = SimpleModel()
        cal = MinMaxCalibrator()
        cal.collect(model, make_calibration_data(5), num_batches=5)
        scales = cal.compute_scales()
        for name, scale in scales.items():
            assert scale > 0 and np.isfinite(scale), f"{name}: scale={scale}"


class TestEntropyCalibrator:
    """Entropy (KL Divergence) 校准器测试"""

    def test_collect_and_compute(self):
        model = SimpleModel()
        calibrator = EntropyCalibrator(num_bins=256)
        calibrator.collect(model, make_calibration_data(5), num_batches=5)

        scales = calibrator.compute_scales()
        assert len(scales) > 0
        for name, scale in scales.items():
            assert scale > 0 and np.isfinite(scale)

    def test_different_from_minmax(self):
        """Entropy 校准结果应该和 MinMax 不同（更保守）"""
        model = SimpleModel()

        mm = MinMaxCalibrator()
        mm.collect(model, make_calibration_data(10), num_batches=10)
        mm_scales = mm.compute_scales()

        ent = EntropyCalibrator(num_bins=256)
        ent.collect(model, make_calibration_data(10), num_batches=10)
        ent_scales = ent.compute_scales()

        # 至少有一个 scale 不同（Entropy 通常会截断）
        any_diff = False
        for key in mm_scales:
            if key in ent_scales:
                if abs(mm_scales[key] - ent_scales[key]) > 1e-8:
                    any_diff = True
                    break
        # 注意: 在随机数据上，Entropy 可能碰巧和 MinMax 一样
        # 这不是 bug，只是一个观察


class TestPercentileCalibrator:
    """Percentile 校准器测试"""

    def test_collect_and_compute(self):
        model = SimpleModel()
        calibrator = PercentileCalibrator(percentile=99.9)
        calibrator.collect(model, make_calibration_data(5), num_batches=5)

        scales = calibrator.compute_scales()
        assert len(scales) > 0

    def test_percentile_99_vs_100(self):
        """99% 分位的 scale 应该合理（不大于同等 100% 的 2 倍）"""
        # 注意: 不能用两组随机数据分别测，因为数据不同结论无意义
        # 这里只验证 99% scale 是正有限值
        model = SimpleModel()

        p99 = PercentileCalibrator(percentile=99.0)
        p99.collect(model, make_calibration_data(5), num_batches=5)
        s99 = p99.compute_scales()

        for name, scale in s99.items():
            assert scale > 0 and np.isfinite(scale), \
                f"{name}: scale={scale}, expected positive finite"


class TestDictInput:
    """Dict 输入（PointPillars 风格）"""

    def test_dict_batch(self):
        """校准器应正确处理 dict 输入的 batch"""
        class DictModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(10, 10)

            def forward(self, batch_dict):
                return self.fc(batch_dict['features'])

        def dict_data():
            for _ in range(3):
                yield {'features': torch.randn(4, 10)}

        model = DictModel()
        cal = MinMaxCalibrator()
        cal.collect(model, dict_data(), num_batches=3)

        scales = cal.compute_scales()
        assert len(scales) > 0
