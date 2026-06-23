"""
对比实验脚本

目标：对比不同配置的效果，找出最优方案

实验设计：
1. Baseline: 不使用数据增强
2. With Augmentation: 使用数据增强
3. ResNet vs VGG: 对比不同模型架构

运行方式:
    python experiments/compare_experiments.py
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import copy

from config import Config
from models.model import get_model
from utils.data_loader import get_cifar10_loaders
from utils.trainer import train_one_epoch, evaluate
from utils.visualize import plot_comparison


def run_experiment(config, experiment_name):
    """
    运行单个实验

    返回:
        results: {'train_acc': [...], 'test_acc': [...]}
    """
    print("\n" + "=" * 70)
    print(f"实验: {experiment_name}")
    print("=" * 70)
    print(f"模型: {config.model_name}")
    print(f"数据增强: {'是' if config.use_augmentation else '否'}")
    print(f"优化器: {config.optimizer}")
    print(f"学习率: {config.learning_rate}")
    print()

    # 准备数据
    train_loader, test_loader = get_cifar10_loaders(config)

    # 创建模型
    model = get_model(config.model_name, config.num_classes)
    model = model.to(config.device)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()

    if config.optimizer == 'SGD':
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay
        )
    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

    scheduler = CosineAnnealingLR(optimizer, T_max=config.num_epochs)

    # 训练
    train_accs = []
    test_accs = []
    best_test_acc = 0.0

    for epoch in range(1, config.num_epochs + 1):
        # 训练
        _, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, config.device, epoch
        )

        # 评估
        _, test_acc = evaluate(
            model, test_loader, criterion, config.device
        )

        # 更新学习率
        scheduler.step()

        # 记录
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        if test_acc > best_test_acc:
            best_test_acc = test_acc

        # 每10个epoch打印一次
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%")

    print(f"\n{experiment_name} 完成!")
    print(f"最终测试准确率: {test_accs[-1]:.2f}%")
    print(f"最佳测试准确率: {best_test_acc:.2f}%")

    return {
        'train_acc': train_accs,
        'test_acc': test_accs,
        'best_acc': best_test_acc
    }


def main():
    print("=" * 70)
    print("对比实验：数据增强的影响")
    print("=" * 70)

    # ========== 实验1: Baseline (无数据增强) ==========
    config1 = Config()
    config1.use_augmentation = False
    config1.num_epochs = 50  # 可以先用较少的epoch快速测试
    results1 = run_experiment(config1, "Baseline (无数据增强)")

    # ========== 实验2: 使用数据增强 ==========
    config2 = Config()
    config2.use_augmentation = True
    config2.num_epochs = 50
    results2 = run_experiment(config2, "使用数据增强")

    # ========== 对比结果 ==========
    print("\n" + "=" * 70)
    print("实验对比")
    print("=" * 70)
    print(f"Baseline 最佳准确率: {results1['best_acc']:.2f}%")
    print(f"数据增强 最佳准确率: {results2['best_acc']:.2f}%")
    print(f"提升: {results2['best_acc'] - results1['best_acc']:.2f}%")

    # 绘制对比图
    results_dict = {
        'Baseline': results1,
        'With Augmentation': results2
    }

    save_path = './outputs/figures/augmentation_comparison.png'
    plot_comparison(results_dict, save_path)

    print("\n实验完成！对比图已保存。")


if __name__ == '__main__':
    main()
