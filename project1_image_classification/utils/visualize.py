"""
可视化工具

用于绘制训练曲线、分析模型性能
"""

import matplotlib.pyplot as plt
import numpy as np
import os


def plot_training_curves(train_losses, train_accs, test_losses, test_accs, save_path):
    """
    绘制训练曲线

    为什么需要可视化？
    - 观察模型是否收敛
    - 发现过拟合（train acc 高，test acc 低）
    - 判断是否需要调整超参数
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(train_losses) + 1)

    # ========== 损失曲线 ==========
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, test_losses, 'r-', label='Test Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Loss Curve', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ========== 准确率曲线 ==========
    ax2.plot(epochs, train_accs, 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, test_accs, 'r-', label='Test Acc', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Accuracy Curve', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'训练曲线已保存到: {save_path}')
    plt.close()


def analyze_overfitting(train_accs, test_accs):
    """
    分析过拟合程度

    过拟合的标志：
    - 训练准确率远高于测试准确率
    - 训练准确率持续上升，测试准确率停滞或下降
    """
    final_train_acc = train_accs[-1]
    final_test_acc = test_accs[-1]
    gap = final_train_acc - final_test_acc

    print("\n" + "=" * 50)
    print("过拟合分析")
    print("=" * 50)
    print(f"最终训练准确率: {final_train_acc:.2f}%")
    print(f"最终测试准确率: {final_test_acc:.2f}%")
    print(f"准确率差距: {gap:.2f}%")

    if gap < 5:
        print("✓ 模型泛化良好，几乎没有过拟合")
    elif gap < 10:
        print("⚠ 轻微过拟合，可以接受")
    elif gap < 20:
        print("⚠ 中度过拟合，建议增加正则化或数据增强")
    else:
        print("✗ 严重过拟合，需要调整模型或训练策略")

    print("=" * 50 + "\n")


def plot_comparison(results_dict, save_path):
    """
    对比不同实验的结果

    results_dict 格式:
    {
        'Baseline': {'train_acc': [...], 'test_acc': [...]},
        'With Augmentation': {'train_acc': [...], 'test_acc': [...]},
    }
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for name, results in results_dict.items():
        epochs = range(1, len(results['train_acc']) + 1)
        ax1.plot(epochs, results['train_acc'], label=f'{name} (Train)', linewidth=2)
        ax2.plot(epochs, results['test_acc'], label=f'{name} (Test)', linewidth=2)

    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'对比图已保存到: {save_path}')
    plt.close()


def print_summary(config, train_acc, test_acc, best_test_acc):
    """
    打印实验总结
    """
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)
    print(f"模型: {config.model_name}")
    print(f"优化器: {config.optimizer}")
    print(f"学习率: {config.learning_rate}")
    print(f"批次大小: {config.batch_size}")
    print(f"数据增强: {'是' if config.use_augmentation else '否'}")
    print(f"训练轮数: {config.num_epochs}")
    print("-" * 60)
    print(f"最终训练准确率: {train_acc:.2f}%")
    print(f"最终测试准确率: {test_acc:.2f}%")
    print(f"最佳测试准确率: {best_test_acc:.2f}%")
    print("=" * 60 + "\n")
