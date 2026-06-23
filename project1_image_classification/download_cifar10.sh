#!/bin/bash

# CIFAR-10 手动下载脚本

echo "开始下载 CIFAR-10 数据集..."
echo "如果下载失败，请手动访问以下链接下载："
echo "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
echo ""

cd data

# 使用 curl 下载（带重试）
curl -L -C - --retry 5 --retry-delay 3 \
  -o cifar-10-python.tar.gz \
  https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz

if [ $? -eq 0 ]; then
    echo ""
    echo "下载成功！正在解压..."
    tar -xzf cifar-10-python.tar.gz

    if [ $? -eq 0 ]; then
        echo "解压成功！"
        echo "数据集已准备好，可以开始训练了。"
    else
        echo "解压失败，请手动解压 cifar-10-python.tar.gz"
    fi
else
    echo "下载失败，请检查网络连接或手动下载。"
fi
