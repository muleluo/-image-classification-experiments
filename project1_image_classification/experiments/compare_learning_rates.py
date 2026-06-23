"""
学习率对比实验

目标: 找出最优学习率
实验: 对比 4 种不同的学习率

运行方式:
    python experiments/compare_learning_rates.py
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from config import Config
from models.model import get_model
from utils.data_loader_mnist import get_mnist_loaders
from utils.trainer import train_one_epoch, evaluate
from utils.visualize import plot_comparison


def run_experiment(learning_rate, experiment_name):
    """
    运行单个学习率实验

    参数:
        learning_rate: 学习率
        experiment_name: 实验名称

    返回:
        results: {'train_acc': [...], 'test_acc': [...], 'best_acc': ...}
    """
    print("\n" + "=" * 70)
    print(f"实验: {experiment_name}")
    print(f"学习率: {learning_rate}")
    print("=" * 70)

    # 配置
    config = Config()
    config.learning_rate = learning_rate  # ← 只改这个
    config.num_epochs = 10  # 快速实验，只训练 10 个 epoch
    config.use_augmentation = True

    # TensorBoard
    log_dir = f'./outputs/logs/lr_comparison/{experiment_name}'
    writer = SummaryWriter(log_dir=log_dir)

    # 准备数据
    train_loader, test_loader = get_mnist_loaders(config)

    # 创建模型
    model = get_model(config.model_name, config.num_classes)
    model = model.to(config.device)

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

        # 记录到 TensorBoard
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/test', test_acc, epoch)

        if test_acc > best_test_acc:
            best_test_acc = test_acc

        # 每 2 个 epoch 打印一次
        if epoch % 2 == 0:
            print(f"Epoch {epoch}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%")

    writer.close()

    print(f"\n{experiment_name} 完成!")
    print(f"最终测试准确率: {test_accs[-1]:.2f}%")
    print(f"最佳测试准确率: {best_test_acc:.2f}%")

    return {
        'train_acc': train_accs,
        'test_acc': test_accs,
        'best_acc': best_test_acc,
        'final_acc': test_accs[-1]
    }


def main():
    print("=" * 70)
    print("学习率对比实验")
    print("=" * 70)
    print("\n实验设置:")
    print("- 模型: ResNet-18")
    print("- 数据集: MNIST")
    print("- 训练轮数: 10 epochs")
    print("- 优化器: SGD")
    print("- 对比变量: 学习率")
    print("\n开始实验...\n")

    # 定义要测试的学习率
    learning_rates = [0.001, 0.01, 0.1, 0.5]

    # 存储所有实验结果
    all_results = {}

    # 运行所有实验
    for lr in learning_rates:
        experiment_name = f"LR_{lr}"
        results = run_experiment(lr, experiment_name)
        all_results[f"LR = {lr}"] = results

    # ========== 对比结果 ==========
    print("\n" + "=" * 70)
    print("实验对比结果")
    print("=" * 70)

    # 打印表格
    print(f"\n{'学习率':<15} {'最终准确率':<15} {'最佳准确率':<15}")
    print("-" * 45)

    best_lr = None
    best_acc = 0

    for name, results in all_results.items():
        lr = name.split(" = ")[1]
        final_acc = results['final_acc']
        best_test_acc = results['best_acc']

        print(f"{lr:<15} {final_acc:>6.2f}%{'':<8} {best_test_acc:>6.2f}%")

        if best_test_acc > best_acc:
            best_acc = best_test_acc
            best_lr = lr

    print("-" * 45)
    print(f"\n🏆 最佳学习率: {best_lr}")
    print(f"🎯 最佳准确率: {best_acc:.2f}%")

    # 绘制对比图
    print("\n生成对比图...")
    save_path = './outputs/figures/learning_rate_comparison.png'
    plot_comparison(all_results, save_path)

    print("\n" + "=" * 70)
    print("实验完成！")
    print("=" * 70)
    print(f"\n📊 对比图已保存到: {save_path}")
    print(f"📈 TensorBoard 日志: ./outputs/logs/lr_comparison/")
    print("\n💡 查看 TensorBoard 可视化:")
    print("   tensorboard --logdir=./outputs/logs/lr_comparison/")
    print("   然后打开浏览器访问: http://localhost:6006")

    # 分析和建议
    print("\n" + "=" * 70)
    print("分析和建议")
    print("=" * 70)

    if float(best_lr) <= 0.01:
        print("\n✅ 最佳学习率较小 (≤ 0.01)")
        print("   - 训练稳定，但可能收敛较慢")
        print("   - 适合精细调优")
    elif float(best_lr) <= 0.1:
        print("\n✅ 最佳学习率适中 (0.01 - 0.1)")
        print("   - 平衡了收敛速度和稳定性")
        print("   - 这是常用的学习率范围")
    else:
        print("\n⚠️  最佳学习率较大 (> 0.1)")
        print("   - 收敛快，但可能不稳定")
        print("   - 建议配合学习率调度器使用")


if __name__ == '__main__':
    main()
