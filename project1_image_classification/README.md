# 图像分类深度学习项目

## 项目简介
这是一个完整的深度学习图像分类教学项目，使用 PyTorch 在 CIFAR-10/MNIST 数据集上训练 CNN 模型。通过对比实验学习深度学习的核心概念：数据增强、学习率调优、模型对比等。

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

## 环境配置

### 1. 安装依赖
```bash
# 使用 requirements.txt 安装（推荐）
pip3 install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 或者手动安装
pip3 install torch torchvision numpy matplotlib tqdm tensorboard reportlab -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 验证环境
```bash
# 运行环境测试脚本
python3 test_setup.py

# 或手动检查 PyTorch
python3 -c "import torch; print(f'PyTorch {torch.__version__}')"
```

**预期结果**: 所有测试通过 ✓

## 快速开始

### 1. 快速测试 (MNIST)
```bash
# 5 个 epoch 快速验证环境
python3 train_mnist_quick.py
```
- 训练时间: 5-10 分钟
- 预期准确率: 99%+
- 生成结果图: `outputs/figures/mnist_quick_test_curves.png`

### 2. 完整训练 (CIFAR-10)
```bash
# 训练 ResNet-18 模型
python3 train.py
```
- 自动下载 CIFAR-10 数据集（约 170MB）
- 训练 50 个 epoch
- 保存最佳模型到 `outputs/checkpoints/`
- 生成训练曲线图到 `outputs/figures/`
- 训练时间: CPU 2-3 小时 / GPU 15-30 分钟

### 3. 学习率对比实验
```bash
python3 experiments/compare_learning_rates.py
```
- 对比 4 种学习率: 0.001, 0.01, 0.1, 0.5
- 生成对比图: `outputs/figures/learning_rate_comparison.png`
- 自动找出最优学习率

### 4. 数据增强对比实验
```bash
python3 experiments/compare_experiments.py
```
- 对比无数据增强 vs 有数据增强
- 分析过拟合情况

## 实验设计

### 核心概念
1. **数据增强**: RandomCrop + RandomFlip，防止过拟合
2. **过拟合**: 训练准确率高但测试准确率低，通过数据增强和正则化解决
3. **学习率调度**: Cosine Annealing，训练初期快速学习，后期精细调整
4. **模型对比**: ResNet-18（残差连接）vs VGG-16（简单堆叠）

### 修改配置
编辑 `config.py` 文件调整超参数：

```python
# 切换模型
config.model_name = 'resnet18'  # 或 'vgg16'

# 开启/关闭数据增强
config.use_augmentation = True  # 或 False

# 调整学习率
config.learning_rate = 0.1

# 调整训练轮数
config.num_epochs = 50

# 切换优化器
config.optimizer = 'SGD'  # 或 'Adam'
```

## TensorBoard 可视化

### 启动 TensorBoard
```bash
# 在新终端窗口运行
tensorboard --logdir=./outputs/logs

# 使用其他端口（如果 6006 被占用）
tensorboard --logdir=./outputs/logs --port=6007
```

### 访问界面
在浏览器打开: http://localhost:6006

### 查看内容
- **SCALARS 标签页**: 
  - Loss/train 和 Loss/test: 训练和测试损失
  - Accuracy/train 和 Accuracy/test: 训练和测试准确率
  - Learning_Rate: 学习率变化曲线
- **实时更新**: 每完成一个 epoch 自动刷新
- **平滑曲线**: 左侧 Smoothing 滑块调整曲线平滑度
- **对比实验**: 自动显示多次训练的对比曲线

### 判断训练状态
✅ **正常训练**: 两条 Loss 曲线都下降，Accuracy 都上升  
⚠️ **过拟合**: train loss 下降但 test loss 上升  
⚠️ **欠拟合**: 两条曲线都很高，没有明显下降

## 预期结果

### MNIST 准确率
- **快速测试 (5 epochs)**: ~99%
- **最佳学习率**: 0.01

### CIFAR-10 准确率参考
- **Baseline (无增强)**: ~85-88%
- **数据增强**: ~90-92%
- **ResNet-18**: ~92-94%
- **VGG-16**: ~90-92%

## 生成实验报告

### 自动生成 PDF 报告
```bash
python3 generate_pdf_report.py
```
生成包含实验结果图表的专业 PDF 报告: `实验报告.pdf`

## 实验报告要点

完成实验后，报告应包含：

1. **实验设置**: 模型架构、超参数、数据增强策略
2. **实验结果**: 训练曲线图、最终准确率、对比表格
3. **分析**: 数据增强效果、过拟合分析、模型对比
4. **结论**: 最佳配置、有效原因、改进方向

## 常见问题

### 环境相关
**Q: 显存不够怎么办？**
```python
config.batch_size = 64  # 或 32，减小 batch size
```

**Q: 训练太慢怎么办？**
```python
config.num_epochs = 20  # 减少训练轮数快速测试
config.model_name = 'resnet18'  # 使用更小的模型
```

**Q: 如何使用 GPU？**  
PyTorch 会自动检测 CUDA GPU 并使用，无需手动配置。

### 训练相关
**Q: 准确率太低？**
- 检查学习率是否合适（建议 0.01-0.1）
- 确认数据增强是否正确开启
- 查看训练曲线判断是否正常

**Q: 过拟合严重？**
- 开启数据增强: `config.use_augmentation = True`
- 增加权重衰减: `config.weight_decay = 5e-4`
- 减少模型复杂度

**Q: 如何加载已保存的模型？**
```python
from utils.trainer import load_checkpoint

checkpoint_path = 'outputs/checkpoints/resnet18_best.pth'
epoch, acc = load_checkpoint(model, optimizer, checkpoint_path, device)
```

## 学习路径

### 适合人群
- 深度学习初学者
- 需要实践项目的学生
- 准备面试的求职者

### 学习目标
通过本项目，你将掌握：
1. ✅ 完整的深度学习训练流程（数据加载→训练→评估→保存）
2. ✅ 对比实验设计和结果分析
3. ✅ 过拟合识别和解决方法
4. ✅ 超参数调优技巧
5. ✅ TensorBoard 可视化使用

### 理解检查清单
完成项目后，确保能回答：
- [ ] 什么是 epoch、batch、learning rate？
- [ ] 数据增强如何防止过拟合？
- [ ] 如何通过训练曲线判断模型状态？
- [ ] ResNet 残差连接的优势是什么？
- [ ] 学习率过大/过小会有什么问题？

### 简历描述示例
```
基于 PyTorch 实现 CIFAR-10 图像分类，使用 ResNet-18 模型，
通过数据增强（RandomCrop、RandomFlip）将测试准确率从 88% 
提升至 92%，并对比分析了不同学习率和模型架构的效果。
使用 TensorBoard 进行训练可视化，生成完整实验报告。
```

## 进阶方向

完成这个项目后，你可以：
1. 🔥 尝试高级数据增强技术（Mixup, CutMix, AutoAugment）
2. 🚀 使用预训练模型进行迁移学习
3. 📊 对比不同优化器（SGD vs Adam vs AdamW）
4. 🎯 在 CIFAR-100 或 ImageNet 上训练
5. 🌟 进入项目二：文本分类（Transformer）

## 参考资料
- [PyTorch 官方文档](https://pytorch.org/docs/)
- [CIFAR-10 数据集](https://www.cs.toronto.edu/~kriz/cifar.html)
- [ResNet 论文](https://arxiv.org/abs/1512.03385)
- [CS231n: 深度学习计算机视觉](http://cs231n.stanford.edu/)
- [Dive into Deep Learning](https://d2l.ai/)

---

**项目维护**: 深度学习实践教学项目  
**适用课程**: 机器学习、深度学习、计算机视觉  
**难度**: 入门级 ⭐⭐
