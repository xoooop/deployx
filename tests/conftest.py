"""Pytest fixtures — 测试用的模型工厂"""

import pytest
import torch
import torch.nn as nn


class TinyCNN(nn.Module):
    """一个小型 CNN 用于测试 — 包含了部署中最常见的算子组合"""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)    # Conv
        self.bn1 = nn.BatchNorm2d(16)                    # BN
        self.relu = nn.ReLU()                            # ReLU
        self.pool = nn.MaxPool2d(2, 2)                   # MaxPool
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)    # Conv
        self.gap = nn.AdaptiveAvgPool2d(1)                # GlobalAvgPool
        self.fc = nn.Linear(32, num_classes)              # FC

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.relu(self.conv2(x))
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class MultiInputModel(nn.Module):
    """多输入模型 — 测试 dict 输入场景"""

    def __init__(self):
        super().__init__()
        self.fc_a = nn.Linear(64, 32)
        self.fc_b = nn.Linear(128, 32)

    def forward(self, feat_a, feat_b):
        a = self.fc_a(feat_a)
        b = self.fc_b(feat_b)
        return a + b  # Add 算子


class PointPillarsDummy(nn.Module):
    """
    PointPillars 风格的 dict 输入模型 — 最贴近你实际场景的测试

    输入: {'voxel_features': ..., 'voxel_coords': ..., 'voxel_num_points': ...}
    """

    def __init__(self, feature_dim=64):
        super().__init__()
        self.pfn = nn.Sequential(
            nn.Linear(4, feature_dim),  # 每个点 4 维 → feature_dim
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.fc = nn.Linear(feature_dim, 10)

    def forward(self, batch_dict):
        voxel_features = batch_dict['voxel_features']    # [N, 32, 4]
        x = self.pfn(voxel_features)                     # [N, 32, feature_dim]
        x = x.mean(dim=1)                                # [N, feature_dim]
        x = self.fc(x)
        return x


@pytest.fixture
def tiny_cnn():
    return TinyCNN()


@pytest.fixture
def dummy_input():
    return torch.randn(1, 3, 32, 32)


@pytest.fixture
def pointpillars_dummy():
    return PointPillarsDummy()


@pytest.fixture
def pointpillars_input():
    return {
        'voxel_features': torch.randn(100, 32, 4),
        'voxel_coords': torch.randint(0, 432, (100, 3)),
        'voxel_num_points': torch.randint(1, 33, (100,)),
    }
