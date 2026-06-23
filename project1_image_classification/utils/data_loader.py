"""
数据加载模块

核心概念：
1. Dataset: 定义如何读取单个样本
2. DataLoader: 批量加载数据，支持多进程、shuffle等
3. Transform: 数据预处理和增强
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def get_cifar10_loaders(config):
    """
    获取 CIFAR-10 的训练集和测试集加载器

    CIFAR-10 数据集：
    - 60000 张 32x32 彩色图片
    - 10 个类别：飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车
    - 50000 训练 + 10000 测试
    """

    # ========== 数据预处理 ==========
    # 为什么需要 Normalize？
    # - 将像素值从 [0,1] 标准化到均值0、方差1
    # - 加速训练收敛，提高模型性能
    # - 这里的均值和标准差是 CIFAR-10 数据集的统计值
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],  # RGB 三个通道的均值
        std=[0.2023, 0.1994, 0.2010]    # RGB 三个通道的标准差
    )

    # ========== 训练集的数据增强 ==========
    if config.use_augmentation:
        train_transform = transforms.Compose([
            # 1. RandomCrop: 随机裁剪
            # - 先padding 4个像素，再随机裁剪回32x32
            # - 作用：让模型看到物体的不同位置，增强泛化能力
            transforms.RandomCrop(32, padding=4),

            # 2. RandomHorizontalFlip: 随机水平翻转
            # - 50%概率翻转图片
            # - 作用：增加数据多样性（如：左边的猫 vs 右边的猫）
            transforms.RandomHorizontalFlip(),

            # 3. 转换为 Tensor 并标准化
            transforms.ToTensor(),
            normalize,
        ])
    else:
        # 不使用数据增强时，只做基本预处理
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])

    # ========== 测试集的预处理 ==========
    # 注意：测试集不做数据增强！
    # 原因：我们要在"标准"数据上评估模型的真实性能
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    # ========== 加载数据集 ==========
    print("正在加载 CIFAR-10 数据集...")

    # 尝试加载数据集，如果失败则重试
    max_retries = 3
    for attempt in range(max_retries):
        try:
            train_dataset = torchvision.datasets.CIFAR10(
                root=config.data_dir,
                train=True,
                download=True,  # 如果本地没有，会自动下载
                transform=train_transform
            )

            test_dataset = torchvision.datasets.CIFAR10(
                root=config.data_dir,
                train=False,
                download=True,
                transform=test_transform
            )
            break  # 成功则跳出循环

        except RuntimeError as e:
            if "File not found or corrupted" in str(e) and attempt < max_retries - 1:
                print(f"\n下载失败，正在重试 ({attempt + 1}/{max_retries})...")
                # 清理损坏的文件
                import os
                import shutil
                data_path = config.data_dir
                if os.path.exists(data_path):
                    for item in os.listdir(data_path):
                        item_path = os.path.join(data_path, item)
                        if os.path.isfile(item_path):
                            os.remove(item_path)
                        elif os.path.isdir(item_path):
                            shutil.rmtree(item_path)
                import time
                time.sleep(2)  # 等待2秒后重试
            else:
                raise  # 最后一次尝试失败，抛出异常

    # ========== 创建 DataLoader ==========
    # DataLoader 的作用：
    # - 自动分批次（batch）
    # - 自动打乱数据（shuffle）
    # - 多进程加载（num_workers）
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,  # 训练时打乱数据，避免模型记住顺序
        num_workers=config.num_workers,
        pin_memory=True  # 加速数据传输到GPU
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,  # 测试时不需要打乱
        num_workers=config.num_workers,
        pin_memory=True
    )

    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"批次大小: {config.batch_size}")
    print(f"训练批次数: {len(train_loader)}")

    return train_loader, test_loader


# CIFAR-10 的类别名称
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]
