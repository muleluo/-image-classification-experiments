"""
主训练脚本

这是整个项目的入口，整合了所有模块

运行方式:
    python train.py

实验流程:
1. 加载配置
2. 准备数据
3. 创建模型
4. 训练模型
5. 评估和可视化
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.tensorboard import SummaryWriter

# 导入自定义模块
from config import config
from models.model import get_model, count_parameters
from utils.data_loader import get_cifar10_loaders
from utils.trainer import train_one_epoch, evaluate, save_checkpoint
from utils.visualize import plot_training_curves, analyze_overfitting, print_summary


def set_seed(seed):
    """
    设置随机种子，保证实验可复现

    为什么需要设置种子？
    - 深度学习训练有很多随机性（权重初始化、数据打乱等）
    - 设置种子后，每次运行结果相同，方便对比实验
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    import random
    np.random.seed(seed)
    random.seed(seed)


def main():
    # ========== 1. 初始化 ==========
    print("=" * 60)
    print("CIFAR-10 图像分类项目")
    print("=" * 60)

    # 设置随机种子
    set_seed(config.seed)

    # 打印配置
    print("\n配置信息:")
    print(config)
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

    # ========== 2. 准备数据 ==========
    print("\n" + "=" * 60)
    print("准备数据")
    print("=" * 60)
    train_loader, test_loader = get_cifar10_loaders(config)

    # ========== 3. 创建模型 ==========
    print("\n" + "=" * 60)
    print("创建模型")
    print("=" * 60)
    model = get_model(config.model_name, config.num_classes)
    model = model.to(config.device)
    print(f"模型: {config.model_name}")
    print(f"设备: {config.device}")
    count_parameters(model)

    # ========== 4. 定义损失函数和优化器 ==========
    print("\n" + "=" * 60)
    print("配置训练")
    print("=" * 60)

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 优化器
    if config.optimizer == 'SGD':
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay
        )
    elif config.optimizer == 'Adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
    else:
        raise ValueError(f"不支持的优化器: {config.optimizer}")

    # 学习率调度器
    # 作用：训练过程中逐渐降低学习率，帮助模型更好地收敛
    if config.lr_scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=config.num_epochs)
    elif config.lr_scheduler == 'step':
        scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    else:
        scheduler = None

    print(f"损失函数: CrossEntropyLoss")
    print(f"优化器: {config.optimizer}")
    print(f"学习率调度: {config.lr_scheduler}")

    # ========== 5. 训练循环 ==========
    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)

    # 记录训练历史
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []
    best_test_acc = 0.0

    for epoch in range(1, config.num_epochs + 1):
        print(f"\nEpoch {epoch}/{config.num_epochs}")
        print("-" * 60)

        # 训练一个 epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, config.device, epoch
        )

        # 在测试集上评估
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, config.device
        )

        # 更新学习率
        if scheduler is not None:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            print(f"学习率: {current_lr:.6f}")

        # 记录历史
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        # ========== 记录到 TensorBoard ==========
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/test', test_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/test', test_acc, epoch)
        if scheduler is not None:
            writer.add_scalar('Learning_Rate', current_lr, epoch)

        # 打印结果
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

        # 保存最佳模型
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            save_path = os.path.join(
                config.checkpoint_dir,
                f'{config.model_name}_best.pth'
            )
            save_checkpoint(model, optimizer, epoch, test_acc, save_path)

    # ========== 6. 可视化和分析 ==========
    print("\n" + "=" * 60)
    print("训练完成，生成报告")
    print("=" * 60)

    # 绘制训练曲线
    figure_path = os.path.join(
        config.figure_dir,
        f'{config.model_name}_curves.png'
    )
    plot_training_curves(
        train_losses, train_accs, test_losses, test_accs, figure_path
    )

    # 分析过拟合
    analyze_overfitting(train_accs, test_accs)

    # 打印总结
    print_summary(config, train_accs[-1], test_accs[-1], best_test_acc)

    # ========== 关闭 TensorBoard Writer ==========
    writer.close()

    print("训练完成！")
    print(f"最佳模型保存在: {config.checkpoint_dir}")
    print(f"训练曲线保存在: {config.figure_dir}")
    print(f"TensorBoard 日志: {config.log_dir}")
    print("\n💡 查看 TensorBoard 可视化:")
    print(f"   tensorboard --logdir={config.log_dir}")


if __name__ == '__main__':
    main()
