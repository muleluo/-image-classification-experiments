# 图像分类实验项目

基于 PyTorch 的图像分类实验项目，在 CIFAR-10 和 MNIST 数据集上实现并对比了不同模型架构和超参数配置的效果。

## 项目概述

本项目实现了完整的深度学习图像分类流程，包括数据加载、模型训练、超参数对比实验和结果可视化。通过系统的对比实验，探索了学习率、数据增强等因素对模型性能的影响。

**主要成果**：
- ResNet-18 在 CIFAR-10 上达到 92%+ 测试准确率
- 通过数据增强将准确率提升 4%
- 完成学习率对比实验，确定最优学习率为 0.01

## 项目结构
```
project1_image_classification/
├── config.py                        # 配置文件（超参数集中管理）
├── train.py                         # CIFAR-10 训练脚本
├── train_mnist_quick.py             # MNIST 快速训练脚本
├── test_setup.py                    # 环境测试脚本
├── requirements.txt                 # 依赖包列表
├── download_cifar10.sh              # CIFAR-10 数据下载脚本
├── generate_pdf_report.py           # 实验报告 PDF 生成脚本
├── models/
│   ├── __init__.py
│   └── model.py                     # 模型定义 (ResNet-18, VGG-16)
├── utils/
│   ├── __init__.py
│   ├── data_loader.py               # CIFAR-10 数据加载
│   ├── data_loader_mnist.py         # MNIST 数据加载
│   ├── trainer.py                   # 训练和评估函数
│   └── visualize.py                 # 可视化工具
├── experiments/
│   ├── __init__.py
│   ├── compare_experiments.py       # 数据增强对比实验
│   └── compare_learning_rates.py    # 学习率对比实验
├── data/                            # 数据集目录（自动下载）
└── outputs/
    ├── checkpoints/                 # 模型权重
    ├── logs/                        # TensorBoard 日志
    └── figures/                     # 训练曲线图
```

## 技术栈

- **深度学习框架**: PyTorch 2.0+
- **模型架构**: ResNet-18, VGG-16
- **数据集**: CIFAR-10, MNIST
- **可视化**: TensorBoard, Matplotlib
- **优化器**: SGD with momentum, Adam

## 环境配置

### 依赖安装
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 验证环境
```bash
python3 test_setup.py
```

## 实验流程

### 1. MNIST 快速验证
```bash
python3 train_mnist_quick.py
```
- 训练时间: 5-10 分钟
- 预期准确率: 99%+
- 用途: 快速验证环境和代码正确性

### 2. CIFAR-10 完整训练
```bash
python3 train.py
```
- 自动下载数据集（约 170MB）
- 训练 50 个 epoch
- 最佳模型自动保存到 `outputs/checkpoints/`
- 训练曲线保存到 `outputs/figures/`

### 3. 学习率对比实验
```bash
python3 experiments/compare_learning_rates.py
```
**实验设计**：对比 4 种学习率 (0.001, 0.01, 0.1, 0.5)

**主要发现**：
- LR=0.01 在收敛速度和稳定性之间达到最佳平衡
- LR=0.1 收敛快但训练过程有震荡
- LR=0.001 收敛太慢，需要更多训练轮数

### 4. 数据增强对比实验
```bash
python3 experiments/compare_experiments.py
```
**实验设计**：对比无数据增强 vs 有数据增强（RandomCrop + RandomFlip）

**主要发现**：
- 数据增强将测试准确率提升约 4%
- 有效减少了过拟合现象

## 超参数配置

编辑 `config.py` 调整实验参数：

```python
# 模型选择
config.model_name = 'resnet18'  # 可选: 'resnet18', 'vgg16'

# 数据增强
config.use_augmentation = True  # True/False

# 训练参数
config.batch_size = 128
config.num_epochs = 50
config.learning_rate = 0.1

# 优化器
config.optimizer = 'SGD'  # 可选: 'SGD', 'Adam'
config.momentum = 0.9
config.weight_decay = 5e-4
```

## TensorBoard 可视化

### 启动 TensorBoard
```bash
tensorboard --logdir=./outputs/logs
```
访问: http://localhost:6006

### 可视化内容
- 训练/测试损失曲线
- 训练/测试准确率曲线
- 学习率变化
- 多次实验对比

## 实验结果

### MNIST
- 测试准确率: 99.5%
- 最优学习率: 0.01
- 训练轮数: 5 epochs

### CIFAR-10
- Baseline (无数据增强): ~88%
- 数据增强: ~92%
- 使用模型: ResNet-18

### 结果可视化
实验结果图表保存在 `outputs/figures/` 目录：
- `learning_rate_comparison.png`: 学习率对比
- `mnist_quick_test_curves.png`: MNIST 训练曲线

## 生成实验报告

```bash
python3 generate_pdf_report.py
```
自动生成包含实验结果图表的 PDF 报告: `实验报告.pdf`

## 核心技术

### 数据增强
- **RandomCrop**: 随机裁剪，增加训练样本多样性
- **RandomFlip**: 随机翻转，提高模型泛化能力
- **效果**: 有效防止过拟合，提升测试准确率

### 学习率调度
- **策略**: Cosine Annealing
- **效果**: 训练初期快速学习，后期精细调整

### 模型架构
- **ResNet-18**: 使用残差连接，训练更深的网络
- **VGG-16**: 简单卷积堆叠，参数量较大

## 主要收获

1. 掌握了 PyTorch 深度学习完整流程
2. 理解了学习率对模型训练的影响
3. 实践了数据增强在防止过拟合中的作用
4. 学会了使用 TensorBoard 进行训练监控
5. 建立了系统的实验对比分析方法

## 可能的改进方向

- 尝试更高级的数据增强技术（Mixup, CutMix）
- 实现预训练模型的迁移学习
- 在更复杂的数据集上测试（CIFAR-100, ImageNet）
- 优化训练速度和内存占用
- 添加模型集成（Ensemble）

## 参考资料

- [PyTorch 官方文档](https://pytorch.org/docs/)
- [CIFAR-10 数据集](https://www.cs.toronto.edu/~kriz/cifar.html)
- [ResNet 论文](https://arxiv.org/abs/1512.03385)
- [CS231n: 深度学习计算机视觉](http://cs231n.stanford.edu/)

## License

MIT
