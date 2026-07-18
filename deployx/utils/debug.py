"""
Debug & 中间结果 Dump 工具

用法:
    deployx deploy model.pt --preset resnet18 --debug

开启 --debug 后:
    1. 保存 ONNX 原始导出 (model_raw.onnx)
    2. 保存 onnxsim 优化后 (model_opt.onnx)
    3. 保存 TRT engine 构建日志
    4. 保存 Benchmark 逐次延迟数据
    5. 保存校准直方图数据 (INT8 模式)
    6. 所有中间文件写入 debug/ 子目录
"""

import os
import json
import time
import numpy as np
from datetime import datetime
from typing import Optional, Any, Dict, List


class DebugSession:
    """
    调试会话——收集并 dump 所有中间结果

    用法:
        dbg = DebugSession("./output", enabled=True)
        dbg.dump_onnx("model_raw.onnx", onnx_bytes)
        dbg.dump_dict("trt_build_log.json", build_log)
        dbg.dump_timing("bench_latencies.npy", latencies)
        dbg.generate_summary()
    """

    def __init__(self, output_dir: str, enabled: bool = False):
        self.enabled = enabled
        if not enabled:
            return

        self.debug_dir = os.path.join(output_dir, "debug")
        os.makedirs(self.debug_dir, exist_ok=True)
        self.start_time = time.time()
        self.artifacts: List[str] = []
        self._log(f"Debug session started at {datetime.now().isoformat()}")

    def _log(self, msg: str):
        if not self.enabled:
            return
        log_path = os.path.join(self.debug_dir, "debug.log")
        with open(log_path, 'a') as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")

    def dump_onnx(self, name: str, model) -> str:
        """保存 ONNX 模型"""
        if not self.enabled:
            return ""
        import onnx
        path = os.path.join(self.debug_dir, name)
        onnx.save(model, path)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        self._log(f"ONNX saved: {name} ({size_mb:.1f} MB)")
        self.artifacts.append(name)
        return path

    def dump_dict(self, name: str, data: dict) -> str:
        """保存字典为 JSON"""
        if not self.enabled:
            return ""
        path = os.path.join(self.debug_dir, name)

        # 处理不可序列化的值
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (set, tuple)):
                return list(obj)
            return str(obj)

        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=convert)
        self._log(f"JSON saved: {name}")
        self.artifacts.append(name)
        return path

    def dump_timing(self, name: str, latencies_ms: list) -> str:
        """保存逐次延迟数据"""
        if not self.enabled:
            return ""
        path = os.path.join(self.debug_dir, name)
        np.save(path, np.array(latencies_ms, dtype=np.float32))
        self._log(f"Timing saved: {name} (mean={np.mean(latencies_ms):.2f}ms)")
        self.artifacts.append(name)
        return path

    def dump_calibration_histograms(self, calibrator) -> str:
        """保存校准直方图"""
        if not self.enabled:
            return ""
        path = os.path.join(self.debug_dir, "calib_histograms.npz")
        hists = {}
        for name, stat in calibrator.stats.items():
            hists[name] = stat.histogram
            hists[f"{name}_min"] = np.array([stat.min_val])
            hists[f"{name}_max"] = np.array([stat.max_val])
        np.savez_compressed(path, **hists)
        self._log(f"Calibration histograms saved: {len(hists)//3} layers")
        self.artifacts.append("calib_histograms.npz")
        return path

    def generate_summary(self) -> str:
        """生成 debug 汇总"""
        if not self.enabled:
            return ""
        elapsed = time.time() - self.start_time
        summary = f"""# Debug Summary

- Session: {datetime.now().isoformat()}
- Duration: {elapsed:.1f}s
- Artifacts: {len(self.artifacts)} files

## Files

"""
        for f in self.artifacts:
            fpath = os.path.join(self.debug_dir, f)
            if os.path.exists(fpath):
                size = os.path.getsize(fpath)
                summary += f"- `debug/{f}` ({size/1024:.1f} KB)\n"

        path = os.path.join(self.debug_dir, "summary.md")
        with open(path, 'w') as f:
            f.write(summary)
        self._log(f"Summary saved")
        return path


class AccuracyValidator:
    """FP32 vs FP16 vs INT8 精度对比"""

    def __init__(self, debug: Optional[DebugSession] = None):
        self.debug = debug
        self.results: Dict[str, dict] = {}

    def compare_outputs(
        self, ref_output: dict, test_output: dict, label: str
    ) -> dict:
        """对比两个引擎的逐层输出"""
        diffs = {}
        for key in ref_output:
            if key in test_output:
                ref = ref_output[key]
                tst = test_output[key]

                abs_diff = np.abs(ref - tst)
                rel_diff = abs_diff / (np.abs(ref) + 1e-10)

                diffs[key] = {
                    'abs_mean': float(np.mean(abs_diff)),
                    'abs_max': float(np.max(abs_diff)),
                    'rel_mean': float(np.mean(rel_diff)),
                    'rel_max': float(np.max(rel_diff)),
                    'has_nan': bool(np.isnan(tst).any()),
                    'shape_match': ref.shape == tst.shape,
                }

        self.results[label] = diffs

        if self.debug:
            self.debug.dump_dict(f"accuracy_{label}.json", diffs)

        return diffs

    def report(self) -> str:
        """生成精度对比报告"""
        lines = ["# Accuracy Report\n"]
        lines.append("| Metric | " + " | ".join(self.results.keys()) + " |")
        lines.append("|" + "|".join(["--------"] * (len(self.results) + 1)) + "|")

        # 汇总所有指标
        all_labels = list(self.results.keys())
        first = self.results[all_labels[0]]
        for key in first:
            row = f"| {key} |"
            for label in all_labels:
                d = self.results[label].get(key, {})
                row += f" mean={d.get('abs_mean', 0):.4e} |"
            lines.append(row)

        return "\n".join(lines)
