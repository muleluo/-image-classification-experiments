"""
模型定义模块

我们会使用 PyTorch 预定义的模型架构，但需要修改以适配 CIFAR-10

关键概念：
- CNN (卷积神经网络): 专门处理图像的神经网络
- ResNet: 使用"残差连接"解决深层网络训练困难的问题
- VGG: 经典的"堆叠卷积层"架构
"""

import torch
import torch.nn as nn
import torchvision.models as models


def get_model(model_name, num_classes=10):
    """
    获取指定的模型

    参数:
        model_name: 模型名称 ('resnet18', 'vgg16')
        num_classes: 分类类别数（CIFAR-10 是 10）

    返回:
        model: PyTorch 模型
    """

    if model_name == 'resnet18':
        model = get_resnet18(num_classes)
    elif model_name == 'vgg16':
        model = get_vgg16(num_classes)
    else:
        raise ValueError(f"不支持的模型: {model_name}")

    return model


def get_resnet18(num_classes=10):
    """
    ResNet-18 模型

    ResNet 的核心思想：残差连接 (Residual Connection)
    - 问题：网络太深时，梯度消失，难以训练
    - 解决：添加"跳跃连接"，让梯度可以直接传播
    - 公式：output = F(x) + x  (F是卷积层，x是输入)

    为什么选 ResNet18？
    - 18层深度适中，训练快
    - 性能好，是实验的常用baseline
    """

    # 加载预训练权重（在 ImageNet 上训练好的）
    # pretrained=False: 从零开始训练
    # pretrained=True: 使用预训练权重（迁移学习）
    model = models.resnet18(pretrained=False)

    # 修改第一层卷积
    # 原因：ImageNet 图片是 224x224，CIFAR-10 是 32x32
    # 需要调整卷积核大小和步长，避免特征图太小
    model.conv1 = nn.Conv2d(
        3, 64,
        kernel_size=3,  # 从 7 改为 3
        stride=1,       # 从 2 改为 1
        padding=1,
        bias=False
    )

    # 移除 MaxPool 层
    # 原因：CIFAR-10 图片太小，再池化会丢失太多信息
    model.maxpool = nn.Identity()

    # 修改最后的全连接层
    # 原因：ImageNet 有 1000 类，CIFAR-10 只有 10 类
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


def get_vgg16(num_classes=10):
    """
    VGG-16 模型

    VGG 的核心思想：简单堆叠
    - 使用小卷积核 (3x3)
    - 不断堆叠卷积层
    - 用池化层降低分辨率

    特点：
    - 结构简单，容易理解
    - 参数量大，训练慢
    - 性能不如 ResNet，但适合作为对比
    """

    model = models.vgg16(pretrained=False)

    # 修改最后的分类器
    # VGG 的分类器是一个 Sequential，包含多个全连接层
    model.classifier[6] = nn.Linear(4096, num_classes)

    return model


def count_parameters(model):
    """
    统计模型参数量

    为什么关心参数量？
    - 参数越多，模型容量越大，但也越容易过拟合
    - 参数越多，训练和推理越慢
    - 参数越多，需要的显存越大
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"总参数量: {total:,}")
    print(f"可训练参数量: {trainable:,}")

    return total, trainable


if __name__ == '__main__':
    # 测试代码：查看模型结构和参数量
    print("=" * 50)
    print("ResNet-18")
    print("=" * 50)
    resnet = get_resnet18()
    count_parameters(resnet)

    print("\n" + "=" * 50)
    print("VGG-16")
    print("=" * 50)
    vgg = get_vgg16()
    count_parameters(vgg)

    # 测试前向传播
    x = torch.randn(1, 3, 32, 32)  # 模拟一张 CIFAR-10 图片
    output = resnet(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")  # 应该是 (1, 10)
