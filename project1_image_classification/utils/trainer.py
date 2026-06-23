"""
训练和评估函数

核心概念：
1. 训练循环：前向传播 → 计算损失 → 反向传播 → 更新参数
2. 评估：在验证集上测试模型性能，不更新参数
"""

import torch
import torch.nn as nn
from tqdm import tqdm


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    训练一个 epoch

    训练流程：
    1. 模型设为训练模式 (model.train())
    2. 遍历所有批次数据
    3. 前向传播：计算预测值
    4. 计算损失：预测值 vs 真实标签
    5. 反向传播：计算梯度
    6. 更新参数：根据梯度调整权重
    """
    model.train()  # 设置为训练模式（启用 Dropout、BatchNorm 等）

    running_loss = 0.0
    correct = 0
    total = 0

    # tqdm: 显示进度条
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')

    for batch_idx, (inputs, targets) in enumerate(pbar):
        # 将数据移到 GPU/CPU
        inputs, targets = inputs.to(device), targets.to(device)

        # ========== 前向传播 ==========
        outputs = model(inputs)  # 得到模型预测 (batch_size, num_classes)

        # ========== 计算损失 ==========
        # CrossEntropyLoss: 分类任务的标准损失函数
        # 它结合了 Softmax 和 NLLLoss
        loss = criterion(outputs, targets)

        # ========== 反向传播 ==========
        optimizer.zero_grad()  # 清空之前的梯度
        loss.backward()        # 计算梯度
        optimizer.step()       # 更新参数

        # ========== 统计指标 ==========
        running_loss += loss.item()

        # 计算准确率
        _, predicted = outputs.max(1)  # 取概率最大的类别
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        # 更新进度条
        pbar.set_postfix({
            'loss': running_loss / (batch_idx + 1),
            'acc': 100. * correct / total
        })

    # 返回平均损失和准确率
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def evaluate(model, test_loader, criterion, device, desc='Test'):
    """
    评估模型

    评估流程：
    1. 模型设为评估模式 (model.eval())
    2. 禁用梯度计算 (torch.no_grad())
    3. 遍历测试集，计算损失和准确率
    """
    model.eval()  # 设置为评估模式（禁用 Dropout、BatchNorm 等）

    running_loss = 0.0
    correct = 0
    total = 0

    # torch.no_grad(): 不计算梯度，节省内存和计算
    with torch.no_grad():
        pbar = tqdm(test_loader, desc=f'[{desc}]')

        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': running_loss / len(test_loader),
                'acc': 100. * correct / total
            })

    # 返回平均损失和准确率
    test_loss = running_loss / len(test_loader)
    test_acc = 100. * correct / total

    return test_loss, test_acc


def save_checkpoint(model, optimizer, epoch, acc, path):
    """
    保存模型检查点

    为什么保存检查点？
    - 训练中断可以恢复
    - 保存最佳模型用于后续推理
    - 可以加载预训练模型继续训练
    """
    state = {
        'model': model.state_dict(),      # 模型参数
        'optimizer': optimizer.state_dict(),  # 优化器状态
        'epoch': epoch,
        'acc': acc,
    }
    torch.save(state, path)
    print(f'模型已保存到: {path}')


def load_checkpoint(model, optimizer, path, device):
    """
    加载模型检查点
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    epoch = checkpoint['epoch']
    acc = checkpoint['acc']

    print(f'模型已加载: epoch={epoch}, acc={acc:.2f}%')
    return epoch, acc
