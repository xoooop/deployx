"""
INT8 校准器

三种校准算法：
    MinMax:     直接用激活值的 min/max 范围
    Entropy:    用 KL 散度最小化来选最优阈值（TensorRT 默认方案）
    Percentile:  截断到指定分位数（对长尾分布更鲁棒）

原理：
    量化公式: q = round((r - zero_point) / scale)
    其中 scale = (r_max - r_min) / (q_max - q_min)

    核心问题: 怎么确定 r_max 和 r_min？
    - FP32 的激活值可能有极端值（outliers）
    - 如果迁就 outlier → scale 过大 → 大部分值量化到同一个 INT8 桶 → 精度丢失
    - 如果截断 outlier → 小部分值饱和，大部分值精度高

    Entropy 算法: 找到"截断后分布与原始分布 KL 散度最小"的截断阈值
    这就是 TensorRT 默认用 KLD calibration 的原因。

用法:
    calibrator = EntropyCalibrator(num_bins=2048)
    calibrator.collect(model, calibration_loader, num_batches=100)
    scales = calibrator.compute_scales()
    # scales: {'layer_name': float_scale, ...}
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Iterator
from collections import defaultdict
from abc import ABC, abstractmethod


class CalibrationStats:
    """单个 tensor 的校准统计信息"""

    def __init__(self, name: str, num_bins: int = 2048):
        self.name = name
        self.num_bins = num_bins
        self.reset()

    def reset(self):
        self.min_val = float('inf')
        self.max_val = float('-inf')
        self.histogram = np.zeros(self.num_bins, dtype=np.int64)
        self.total_count = 0
        self.range_initialized = False

    def update(self, tensor: torch.Tensor):
        """每次 forward 调用这个来累积统计信息"""
        data = tensor.detach().cpu().numpy().flatten()
        if data.size == 0:
            return

        self.min_val = min(self.min_val, data.min())
        self.max_val = max(self.max_val, data.max())
        self.total_count += data.size

    def update_with_histogram(self, tensor: torch.Tensor):
        """累积直方图（用于 Entropy 校准）"""
        data = tensor.detach().cpu().numpy().flatten()
        if data.size == 0:
            return

        self.min_val = min(self.min_val, data.min())
        self.max_val = max(self.max_val, data.max())

        if not self.range_initialized:
            self.range_initialized = True
            self._hist_min = self.min_val
            self._hist_max = self.max_val
        else:
            # 范围扩展（允许后续 batch 有更大值）
            if data.min() < self._hist_min:
                self._hist_min = data.min()
            if data.max() > self._hist_max:
                self._hist_max = data.max()

        hist, _ = np.histogram(data, bins=self.num_bins,
                                range=(self._hist_min, self._hist_max))
        self.histogram += hist
        self.total_count += data.size

    def get_range(self) -> Tuple[float, float]:
        return (self.min_val, self.max_val)


class BaseCalibrator(ABC):
    """校准器基类"""

    def __init__(self, num_bins: int = 2048, per_channel: bool = False):
        """
        参数:
            num_bins:     直方图 bin 数量（仅 Entropy 算法用）
            per_channel:  是否按通道分别校准（对 Conv 权重更精确）
        """
        self.num_bins = num_bins
        self.per_channel = per_channel
        self.stats: Dict[str, CalibrationStats] = {}
        self._hooks = []
        self._hook_to_name: Dict = {}

    def collect(
        self,
        model: torch.nn.Module,
        calibration_data: Iterator,
        num_batches: int = 100,
        use_histogram: bool = True,
    ):
        """
        收集校准统计数据

        参数:
            model:              PyTorch 模型
            calibration_data:   校准数据集（迭代器，每次返回 batch）
            num_batches:        校准批次数
            use_histogram:      是否收集直方图（Entropy 算法需要）
        """
        self._register_hooks(model)
        model.eval()

        # 有 GPU 就用，没有就在 CPU 跑
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            model = model.cuda()

        with torch.no_grad():
            for batch_idx, batch in enumerate(calibration_data):
                if batch_idx >= num_batches:
                    break

                # 处理不同的 batch 格式
                if isinstance(batch, torch.Tensor):
                    inp = batch.cuda() if use_cuda else batch
                    model(inp)
                elif isinstance(batch, dict):
                    inp = {k: v.cuda() if use_cuda else v
                           for k, v in batch.items()}
                    try:
                        model(**inp)
                    except TypeError:
                        model(inp)
                elif isinstance(batch, (list, tuple)):
                    inp = [x.cuda() if use_cuda and isinstance(x, torch.Tensor)
                           else x for x in batch]
                    model(*inp)

        self._remove_hooks()
        if use_cuda:
            model = model.cpu()

    def _hook_fn(self, name: str, module, inp, out):
        """前向 hook：记录每层的输入输出"""
        # 只收集输出激活值（输入通常是上一层已经收集过的）
        if isinstance(out, torch.Tensor):
            key = f"{name}.output"
            if key not in self.stats:
                self.stats[key] = CalibrationStats(key, self.num_bins)
            self.stats[key].update_with_histogram(out)
        elif isinstance(out, (list, tuple)):
            for i, o in enumerate(out):
                if isinstance(o, torch.Tensor):
                    key = f"{name}.output_{i}"
                    if key not in self.stats:
                        self.stats[key] = CalibrationStats(key, self.num_bins)
                    self.stats[key].update_with_histogram(o)

    def _register_hooks(self, model):
        for name, module in model.named_modules():
            if len(list(module.children())) == 0 and not isinstance(
                module, torch.nn.Identity
            ):
                hook = module.register_forward_hook(
                    lambda m, inp, out, n=name: self._hook_fn(n, m, inp, out)
                )
                self._hooks.append(hook)
                self._hook_to_name[hook] = name

    def _remove_hooks(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    @abstractmethod
    def compute_scales(self) -> Dict[str, float]:
        """计算每层的量化 scale。子类实现具体算法。"""
        ...

    def compute_scales_per_channel(self) -> Dict[str, np.ndarray]:
        """按通道计算 scale（per-channel 量化）"""
        raise NotImplementedError("per-channel 量化在 v0.2 实现")


class MinMaxCalibrator(BaseCalibrator):
    """
    最小-最大校准器

    最简单的方案：scale = max(|min|, |max|) / 127
    对称量化，zero_point = 0
    """

    def compute_scales(self) -> Dict[str, float]:
        scales = {}
        for name, stat in self.stats.items():
            abs_max = max(abs(stat.min_val), abs(stat.max_val))
            if abs_max < 1e-10:
                scales[name] = 1.0
            else:
                # INT8 对称量化: [-127, 127] 表示 FP32 范围 [-scale*127, scale*127]
                scales[name] = abs_max / 127.0
        return scales


class EntropyCalibrator(BaseCalibrator):
    """
    KL 散度校准器（TensorRT 默认算法）

    原理:
        1. 用 FP32 数据跑 N 个 batch，累积激活值直方图
        2. 对每个可能的截断阈值 T，将直方图中 >T 的部分截断到 T
        3. 将截断后的分布与原始分布做 KL 散度比较
        4. 选择 KL 散度最小的 T 作为最佳截断点
        5. scale = T / 127

    参考:
        TensorRT 源码中的 IInt8EntropyCalibrator2
        https://on-demand.gputechconf.com/gtc/2017/presentation/s7310-8-bit-inference-with-tensorrt.pdf
    """

    def __init__(self, num_bins: int = 2048):
        super().__init__(num_bins=num_bins, per_channel=False)

    def compute_scales(self) -> Dict[str, float]:
        scales = {}
        for name, stat in self.stats.items():
            threshold = self._find_optimal_threshold(stat)
            if threshold < 1e-10:
                scales[name] = 1.0
            else:
                scales[name] = threshold / 127.0
        return scales

    def _find_optimal_threshold(self, stat: CalibrationStats) -> float:
        """
        用 KL 散度找最优截断阈值

        算法:
            1. 将直方图归一化为概率分布 P
            2. 从 128 个 bin 开始到 num_bins，逐个设为截断点 T
            3. 对于每个 T:
               a. 将 T 之后的 bin 全部截断
               b. 将 P[T:] 的计数量化到 128 个桶（模拟 INT8）
               c. 展开回原始 bin 数（反量化）
               d. 计算 KL(P || Q)，Q 是量化后的分布
            4. 选 KL 最小的 T
        """
        hist = stat.histogram.astype(np.float64)
        if hist.sum() < 10:
            return max(abs(stat.min_val), abs(stat.max_val))

        # 归一化
        P = hist / hist.sum()

        # 从 128 个 bin 开始搜索（INT8 有 128 个正桶 + 128 个负桶 + 1 个零 = 255 个有效值）
        num_quant_bins = 128  # INT8 正半轴
        best_kl = float('inf')
        best_threshold = stat.num_bins

        for T in range(num_quant_bins, stat.num_bins + 1, 16):
            # 截断分布
            reference = P[:T].copy()
            reference /= reference.sum()  # re-normalize

            # 量化到 128 个桶
            candidate = _quantize_histogram(reference, num_quant_bins)

            # 反量化回原始 bin 数（展开到 T 个 bin）
            expanded = _dequantize_histogram(candidate, T)

            # 计算 KL 散度
            kl = _kl_divergence(reference, expanded)
            if kl < best_kl:
                best_kl = kl
                best_threshold = T

        # 将 bin 索引转换回实际值
        bin_width = (stat.max_val - stat.min_val) / stat.num_bins
        threshold_val = stat.min_val + best_threshold * bin_width

        return max(abs(threshold_val), abs(stat.min_val), abs(stat.max_val))


class PercentileCalibrator(BaseCalibrator):
    """
    分位数校准器

    截断到 percentile% 的分位数，忽略长尾的极端值。
    对激活值分布有 heavy tail 的模型（如 Transformer）更有效。
    """

    def __init__(self, percentile: float = 99.99, num_bins: int = 2048):
        """
        参数:
            percentile: 保留的分位数 (0-100)。99.99 表示忽略 0.01% 的极端值
        """
        super().__init__(num_bins=num_bins, per_channel=False)
        self.percentile = percentile

    def compute_scales(self) -> Dict[str, float]:
        scales = {}
        for name, stat in self.stats.items():
            hist = stat.histogram.astype(np.float64)
            if hist.sum() < 10:
                abs_max = max(abs(stat.min_val), abs(stat.max_val))
                scales[name] = abs_max / 127.0 if abs_max > 1e-10 else 1.0
                continue

            # 从直方图计算分位数
            cdf = np.cumsum(hist) / hist.sum()
            bin_idx = np.searchsorted(cdf, self.percentile / 100.0)
            bin_idx = min(bin_idx, stat.num_bins - 1)

            bin_width = (stat.max_val - stat.min_val) / stat.num_bins
            threshold = stat.min_val + bin_idx * bin_width
            abs_max = max(abs(threshold), abs(stat.min_val), abs(stat.max_val))

            scales[name] = abs_max / 127.0 if abs_max > 1e-10 else 1.0

        return scales


# ---- 辅助函数 ----

def _quantize_histogram(hist: np.ndarray, num_bins: int) -> np.ndarray:
    """将直方图量化到更少的 bin"""
    src_bins = len(hist)
    merged = np.zeros(num_bins, dtype=np.float64)

    for i in range(src_bins):
        dst_idx = int(i * num_bins / src_bins)
        dst_idx = min(dst_idx, num_bins - 1)
        merged[dst_idx] += hist[i]

    return merged


def _dequantize_histogram(hist: np.ndarray, target_bins: int) -> np.ndarray:
    """将量化后的直方图展开回原始 bin 数"""
    src_bins = len(hist)
    expanded = np.zeros(target_bins, dtype=np.float64)

    for i in range(src_bins):
        start = int(i * target_bins / src_bins)
        end = int((i + 1) * target_bins / src_bins)
        end = min(end, target_bins)
        if end > start:
            expanded[start:end] = hist[i] / (end - start)

    return expanded


def _kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """计算 KL(P || Q)，0 * log(0) = 0"""
    # 避免 log(0)
    eps = 1e-12
    p = np.maximum(p, eps)
    q = np.maximum(q, eps)

    kl = np.sum(p * np.log(p / q))
    return float(kl)
