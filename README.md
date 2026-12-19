# 用 C 从零实现 MNIST 手写数字识别

一张 28 × 28 的灰度图片如何变成 10 个数字的概率？这个项目用 C 实现矩阵运算、计算图、反向传播和参数更新，再用一个带残差连接的多层感知机完成分类。Python 只负责下载和整理数据。

## 模型

```text
28 × 28 灰度图 → 784 维向量
                  ↓
             Linear + ReLU → h₀（16 维）
                  ↓
       h₁ = h₀ + ReLU(W₁h₀ + b₁)
                  ↓
            Linear + Softmax → P(0), …, P(9)
```

[create_mnist_model](main.c#L245-L284) 把算子连接成计算图。两个隐藏层都是 16 维，因此可以直接相加。训练用交叉熵计算损失，默认跑 3 个 epoch，每批 50 个样本，学习率为 0.01。

## 在 Windows 上运行

当前平台层使用 Windows 的 `VirtualAlloc`、`BCryptGenRandom` 和 `fopen_s`。准备 Python 和带 Windows SDK 的 Visual Studio C++ 构建工具，在 **x64 Native Tools Command Prompt** 里进入仓库根目录。

### 1. 生成数据

```bat
python -m pip install numpy torch torchvision
python mnist.py
```

[mnist.py](mnist.py) 将数据下载到 `data/`，再在当前目录写入四个文件。虽然扩展名是 `.mat`，文件内容采用 NumPy `tofile` 输出的无头 `float32` 数组，按行连续存放。

| 文件 | 样本数 | 每个样本 |
| --- | ---: | --- |
| `train_images.mat` | 60,000 | 784 个归一化到 [0, 1] 的像素 |
| `train_labels.mat` | 60,000 | 1 个类别编号 |
| `test_images.mat` | 10,000 | 784 个像素 |
| `test_labels.mat` | 10,000 | 1 个类别编号 |

### 2. 编译与训练

```bat
cl /std:c17 /O2 /utf-8 main.c /Fe:mnist.exe bcrypt.lib
mnist.exe
```

`main.c` 已直接包含内存池和随机数模块，编译时只需传入这一个源文件。程序从运行目录读取四个数据文件，并把标签转为 one-hot 向量。

每轮结束后，查看 `Test Completed` 行中的准确率和平均损失。`pre-training output` 打印第一张训练图的预测，`post-training output` 打印第一张测试图的预测。要比较同一样本在训练前后的变化，需要让两次前向传播使用同一张图。

## 建议阅读顺序

1. [网络定义](main.c#L245-L284) 从各层参数形状理解一次前向计算。
2. [计算图](main.c#L737) 从输出节点收集依赖，随后按顺序计算各节点的值和梯度。
3. [训练循环](main.c#L940) 查看样本打乱、批内梯度累积、权重更新和测试集评估。
4. [Arena 内存池](malloc/malloc.c) 与 [随机数生成器](rand/rand.c) 是矩阵分配和权重初始化的底层实现。
