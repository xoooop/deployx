"""性能报告生成器"""

import os
from datetime import datetime


def generate_report(
    output_dir: str,
    model_info: dict,
    perf: dict,
    engine_path: str,
    precision: str,
) -> str:
    """生成 Markdown 性能报告"""
    operators = model_info.get('operators', {})
    op_count = len(operators)
    param_count = model_info.get('param_count', 0)
    input_shape = model_info.get('input_shape', 'N/A')
    output_shape = model_info.get('output_shape', 'N/A')
    model_type = model_info.get('model_type', 'N/A')

    report = f"""# DeployX 部署报告

**生成时间**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

---

## 模型信息

| 项目 | 值 |
|------|-----|
| 参数量 | {param_count:,} |
| 输入 shape | {input_shape} |
| 输出 shape | {output_shape} |
| 算子种类 | {op_count} |
| 模型类型 | {model_type} |

## 算子统计

| 算子 | 数量 |
|------|------|
"""
    for op, count in sorted(operators.items(), key=lambda x: -x[1])[:20]:
        report += f"| {op} | {count} |\n"

    engine_size = os.path.getsize(engine_path) / (1024 * 1024)

    pytorch_str = f"{perf['pytorch_latency_ms']} ms" if perf['pytorch_latency_ms'] is not None else "未测量"
    speedup_str = f"**{perf['speedup']}×**" if perf['speedup'] is not None else "未测量"

    report += f"""
## 性能测试

| 指标 | 值 |
|------|------|
| 精度 | {precision.upper()} |
| Engine 大小 | {engine_size:.1f} MB |
| PyTorch 延迟 | {pytorch_str} |
| TRT 延迟 | {perf['trt_latency_ms']} ms |
| 加速比 | {speedup_str} |
| 吞吐量 | {perf['trt_throughput_fps']} FPS |

---

> 由 [DeployX](https://github.com/xoooop/deployx) v0.1.0 生成
"""

    report_path = os.path.join(output_dir, "deploy_report.md")
    with open(report_path, 'w') as f:
        f.write(report)

    return report_path
