"""
模型预设配置

预设 = 一套已知的模型配置
    包括: 输入 shape、模型架构信息、ONNX 导出参数

添加新预设:
    1. 在这里注册
    2. 写对应的导出逻辑 (如果需要特殊处理)
"""

import torch
import numpy as np

AVAILABLE_PRESETS = {
    'resnet18': {
        'description': 'ResNet-18 图像分类',
        'input_shape': (1, 3, 224, 224),
        'params': '11.7M',
        'model_class': 'torchvision.models.resnet18',
        'task': 'classification',
    },
    'resnet50': {
        'description': 'ResNet-50 图像分类',
        'input_shape': (1, 3, 224, 224),
        'params': '25.6M',
        'model_class': 'torchvision.models.resnet50',
        'task': 'classification',
    },
    'yolov8n': {
        'description': 'YOLOv8 Nano — 2D 目标检测 (最快)',
        'input_shape': (1, 3, 640, 640),
        'params': '3.2M',
        'model_class': 'ultralytics.YOLO',
        'task': 'detection',
        'model_name': 'yolov8n.pt',
    },
    'yolov8s': {
        'description': 'YOLOv8 Small — 2D 目标检测 (平衡)',
        'input_shape': (1, 3, 640, 640),
        'params': '11.2M',
        'model_class': 'ultralytics.YOLO',
        'task': 'detection',
        'model_name': 'yolov8s.pt',
    },
    'pointpillars': {
        'description': 'PointPillars — 3D 点云目标检测 (KITTI)',
        'input_shape': {
            'voxel_features': (12000, 32, 4),
            'voxel_coords': (12000, 3),
            'voxel_num_points': (12000,),
        },
        'params': '4.8M',
        'model_class': 'pcdet.models.detectors.PointPillar',
        'task': '3d_detection',
    },
}


def get_example_input(preset_name: str):
    """根据预设名生成样例输入 (随机数据)"""
    if preset_name not in AVAILABLE_PRESETS:
        raise ValueError(f"未知预设: {preset_name}。可用: {list(AVAILABLE_PRESETS.keys())}")

    cfg = AVAILABLE_PRESETS[preset_name]
    input_shape = cfg['input_shape']

    if isinstance(input_shape, tuple):
        return torch.randn(*input_shape)
    elif isinstance(input_shape, dict):
        return {
            k: torch.randn(*v) for k, v in input_shape.items()
        }
    else:
        raise TypeError(f"不支持的 shape 类型: {type(input_shape)}")


def get_preset_info(preset_name: str) -> dict:
    """获取预设的完整配置信息"""
    if preset_name not in AVAILABLE_PRESETS:
        raise ValueError(f"未知预设: {preset_name}")
    return AVAILABLE_PRESETS[preset_name]
