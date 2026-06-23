"""
快速测试脚本 - 使用 MNIST 数据集

目的：
1. 快速验证整个训练流程
2. 看到完整的训练过程
3. 理解输出结果

运行方式:
    python3 train_mnist_quick.py
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from config import Config
from models.model import get_model, count_parameters
from utils.data_loader_mnist import get_mnist_loaders
from utils.trainer import train_one_epoch, evaluate, save_checkpoint
from utils.visualize import plot_training_curves, analyze_overfitting, print_summary


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    import random
    np.random.seed(seed)
    random.seed(seed)


def main():
    print("=" * 60)
    print("快速测试 - MNIST 手写数字识别")
    print("=" * 60)

    # 配置
    config = Config()
    config.num_classes = 10  # MNIST 也是 10 类
    config.num_epochs = 5    # 快速测试，只训练 5 个 epoch
    config.batch_size = 128
    config.learning_rate = 0.01
    config.use_augmentation = False  # MNIST 不需要复杂的数据增强

    set_seed(config.seed)

    print("\n配置信息:")
    print(f"数据集: MNIST")
    print(f"模型: {config.model_name}")
    print(f"训练轮数: {config.num_epochs}")
    print(f"批次大小: {config.batch_size}")
    print(f"学习率: {config.learning_rate}")
    print(f"设备: {config.device}")
    print()

    # 创建输出目录
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(config.figure_dir, exist_ok=True)

    # ========== 创建 TensorBoard Writer ==========
    writer = SummaryWriter(log_dir=config.log_dir)
    print(f"\n📊 TensorBoard 日志保存在: {config.log_dir}")
    print("💡 运行以下命令查看实时可视化:")
    print(f"   tensorboard --logdir={config.log_dir}")
    print("   然后打开浏览器访问: http://localhost:6006\n")

    # 准备数据
    print("=" * 60)
    print("准备数据")
    print("=" * 60)
    train_loader, test_loader = get_mnist_loaders(config)

    # 创建模型
    print("\n" + "=" * 60)
    print("创建模型")
    print("=" * 60)
    model = get_model(config.model_name, config.num_classes)
    model = model.to(config.device)
    print(f"模型: {config.model_name}")
    count_parameters(model)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.num_epochs)

    # 训练
    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)

    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []
    best_test_acc = 0.0

    for epoch in range(1, config.num_epochs + 1):
        print(f"\nEpoch {epoch}/{config.num_epochs}")
        print("-" * 60)

        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, config.device, epoch
        )

        # 评估
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, config.device
        )

        # 更新学习率
        scheduler.step()

        # 记录
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        # ========== 记录到 TensorBoard ==========
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/test', test_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/test', test_acc, epoch)
        writer.add_scalar('Learning_Rate', scheduler.get_last_lr()[0], epoch)

        if test_acc > best_test_acc:
            best_test_acc = test_acc

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

    # 可视化
    print("\n" + "=" * 60)
    print("生成报告")
    print("=" * 60)

    figure_path = os.path.join(
        config.figure_dir,
        'mnist_quick_test_curves.png'
    )
    plot_training_curves(
        train_losses, train_accs, test_losses, test_accs, figure_path
    )

    analyze_overfitting(train_accs, test_accs)

    print_summary(config, train_accs[-1], test_accs[-1], best_test_acc)

    # ========== 关闭 TensorBoard Writer ==========
    writer.close()

    print("\n" + "=" * 60)
    print("快速测试完成！")
    print("=" * 60)
    print(f"训练曲线已保存到: {figure_path}")
    print(f"TensorBoard 日志: {config.log_dir}")
    print("\n接下来可以:")
    print("1. 查看训练曲线图，理解训练过程")
    print("2. 运行 TensorBoard 查看实时可视化:")
    print(f"   tensorboard --logdir={config.log_dir}")
    print("3. 等待 CIFAR-10 下载完成后，运行完整训练")
    print("4. 尝试修改配置，做对比实验")


if __name__ == '__main__':
    main()
