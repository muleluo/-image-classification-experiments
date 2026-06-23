"""
使用 MNIST 数据集的快速测试版本

MNIST 数据集：
- 手写数字识别（0-9）
- 28x28 灰度图片
- 只有 11MB，下载快
- 用于快速测试整个训练流程
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def get_mnist_loaders(config):
    """
    获取 MNIST 的训练集和测试集加载器
    """

    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize(32),  # 调整到 32x32，匹配 CIFAR-10
        transforms.Grayscale(num_output_channels=3),  # 转为3通道
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    print("正在加载 MNIST 数据集...")

    train_dataset = torchvision.datasets.MNIST(
        root=config.data_dir,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = torchvision.datasets.MNIST(
        root=config.data_dir,
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )

    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")

    return train_loader, test_loader
