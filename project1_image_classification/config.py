"""
配置文件 - 集中管理所有超参数

为什么需要配置文件？
- 方便对比实验（只需修改这里的参数）
- 避免在代码中硬编码数字
- 便于复现实验结果
"""

import torch

class Config:
    # ========== 数据相关 ==========
    data_dir = './data'
    num_classes = 10  # CIFAR-10 有 10 个类别

    # ========== 训练相关 ==========
    batch_size = 128  # 每次训练使用多少张图片
    num_epochs = 50   # 训练多少轮
    learning_rate = 0.1  # 学习率：控制参数更新的步长

    # ========== 模型相关 ==========
    model_name = 'resnet18'  # 可选: 'resnet18', 'vgg16'

    # ========== 优化器相关 ==========
    optimizer = 'SGD'  # 可选: 'SGD', 'Adam'
    momentum = 0.9     # SGD 的动量参数
    weight_decay = 5e-4  # 权重衰减（L2正则化）

    # ========== 学习率调度 ==========
    # 学习率会在训练过程中逐渐降低，帮助模型更好地收敛
    lr_scheduler = 'cosine'  # 可选: 'step', 'cosine'

    # ========== 数据增强 ==========
    use_augmentation = True  # 是否使用数据增强
    use_mixup = False  # 是否使用 Mixup（高级技巧）

    # ========== 其他 ==========
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    num_workers = 4  # 数据加载的并行进程数
    seed = 42  # 随机种子，保证实验可复现

    # ========== 输出路径 ==========
    checkpoint_dir = './outputs/checkpoints'
    log_dir = './outputs/logs'
    figure_dir = './outputs/figures'

    def __repr__(self):
        """打印配置信息"""
        return '\n'.join([f'{k}: {v}' for k, v in self.__dict__.items() if not k.startswith('_')])


# 创建默认配置实例
config = Config()
