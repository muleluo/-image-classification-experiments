"""
环境测试脚本

运行这个脚本来验证：
1. PyTorch 是否正确安装
2. 能否加载数据
3. 模型是否可以运行
4. GPU 是否可用

运行方式:
    python3 test_setup.py
"""

import sys

def test_imports():
    """测试必要的库是否安装"""
    print("=" * 60)
    print("测试 1: 检查依赖包")
    print("=" * 60)

    try:
        import torch
        print(f"✓ PyTorch 版本: {torch.__version__}")
    except ImportError:
        print("✗ PyTorch 未安装")
        return False

    try:
        import torchvision
        print(f"✓ TorchVision 版本: {torchvision.__version__}")
    except ImportError:
        print("✗ TorchVision 未安装")
        return False

    try:
        import numpy
        print(f"✓ NumPy 版本: {numpy.__version__}")
    except ImportError:
        print("✗ NumPy 未安装")
        return False

    try:
        import matplotlib
        print(f"✓ Matplotlib 版本: {matplotlib.__version__}")
    except ImportError:
        print("✗ Matplotlib 未安装")
        return False

    try:
        import tqdm
        print(f"✓ tqdm 已安装")
    except ImportError:
        print("✗ tqdm 未安装")
        return False

    return True


def test_device():
    """测试 GPU 是否可用"""
    print("\n" + "=" * 60)
    print("测试 2: 检查计算设备")
    print("=" * 60)

    import torch

    if torch.cuda.is_available():
        print(f"✓ CUDA 可用")
        print(f"  GPU 数量: {torch.cuda.device_count()}")
        print(f"  GPU 名称: {torch.cuda.get_device_name(0)}")
        device = 'cuda'
    elif torch.backends.mps.is_available():
        print(f"✓ Apple Silicon GPU (MPS) 可用")
        device = 'mps'
    else:
        print(f"⚠ 只有 CPU 可用（训练会比较慢）")
        device = 'cpu'

    print(f"  使用设备: {device}")
    return device


def test_model():
    """测试模型是否可以创建和运行"""
    print("\n" + "=" * 60)
    print("测试 3: 测试模型")
    print("=" * 60)

    import torch
    from models.model import get_model

    try:
        # 创建模型
        model = get_model('resnet18', num_classes=10)
        print("✓ ResNet-18 模型创建成功")

        # 测试前向传播
        x = torch.randn(2, 3, 32, 32)  # 2张图片
        output = model(x)

        assert output.shape == (2, 10), f"输出形状错误: {output.shape}"
        print(f"✓ 前向传播成功，输出形状: {output.shape}")

        return True
    except Exception as e:
        print(f"✗ 模型测试失败: {e}")
        return False


def test_data_loader():
    """测试数据加载"""
    print("\n" + "=" * 60)
    print("测试 4: 测试数据加载")
    print("=" * 60)

    try:
        from config import config
        from utils.data_loader import get_cifar10_loaders

        # 临时修改配置，加快测试
        config.batch_size = 4
        config.num_workers = 0

        print("正在下载/加载 CIFAR-10 数据集...")
        train_loader, test_loader = get_cifar10_loaders(config)

        # 获取一个批次
        images, labels = next(iter(train_loader))

        assert images.shape == (4, 3, 32, 32), f"图片形状错误: {images.shape}"
        assert labels.shape == (4,), f"标签形状错误: {labels.shape}"

        print(f"✓ 数据加载成功")
        print(f"  图片形状: {images.shape}")
        print(f"  标签形状: {labels.shape}")
        print(f"  训练集大小: {len(train_loader.dataset)}")
        print(f"  测试集大小: {len(test_loader.dataset)}")

        return True
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        return False


def test_training_step():
    """测试一个训练步骤"""
    print("\n" + "=" * 60)
    print("测试 5: 测试训练步骤")
    print("=" * 60)

    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from models.model import get_model

        # 创建模型
        model = get_model('resnet18', num_classes=10)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01)

        # 模拟一个批次
        images = torch.randn(4, 3, 32, 32)
        labels = torch.randint(0, 10, (4,))

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"✓ 训练步骤成功")
        print(f"  损失值: {loss.item():.4f}")

        return True
    except Exception as e:
        print(f"✗ 训练步骤失败: {e}")
        return False


def main():
    print("\n" + "=" * 60)
    print("CIFAR-10 项目环境测试")
    print("=" * 60)

    results = []

    # 运行所有测试
    results.append(("依赖包", test_imports()))

    if results[0][1]:  # 只有依赖包安装成功才继续
        results.append(("计算设备", test_device() is not None))
        results.append(("模型", test_model()))
        results.append(("数据加载", test_data_loader()))
        results.append(("训练步骤", test_training_step()))

    # 打印总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name}: {status}")
        if not passed:
            all_passed = False

    print("=" * 60)

    if all_passed:
        print("\n🎉 所有测试通过！你可以开始训练了。")
        print("\n运行以下命令开始训练:")
        print("    python3 train.py")
    else:
        print("\n⚠️  部分测试失败，请先解决环境问题。")
        print("\n如果 PyTorch 未安装，运行:")
        print("    pip3 install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple")


if __name__ == '__main__':
    main()
