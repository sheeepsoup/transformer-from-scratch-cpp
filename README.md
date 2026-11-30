# Transformer from Scratch · C++

从零用 C++ 手写 Transformer 的学习项目。通过逐步实现文本编码、Embedding、归一化和注意力计算，理解数据如何在模型中流动，以及每个矩阵运算的含义。

项目持续开发中，当前提交是学习过程中的源码快照，尚未形成完整、可训练的语言模型。

## 当前进度

- UTF-8 字节级 Tokenizer：把每个字节直接作为 token 编号，词表大小为 256。
- Token Embedding：每种 token 对应 256 维浮点向量。
- 可学习位置 Embedding：当前位置表容量为 128 个 token。
- 基于正态分布的随机权重初始化。
- LayerNorm 与手写二维矩阵乘法。
- Q、K、V 和缩放点积注意力分数的初步实现，相关权重组织、转置和调用流程仍在完善。

## 学习路线

```text
UTF-8 文本
  → 字节编号
  → Token Embedding + 位置 Embedding
  → LayerNorm
  → Q / K / V
  → 缩放点积注意力
  → 因果掩码与 Softmax
  → 注意力输出、残差连接与前馈网络
  → 预测、损失函数与反向传播
```

上面展示的是目标流程，后半部分尚未实现。

## 目录

```text
Project1/
├── Project1.slnx
└── Project1/
    ├── tokenizer.h / tokenizer.cpp   # 当前主要实现
    ├── transformer.h / transformer.cpp
    ├── encoder.h / encoder.cpp       # 预留文件
    ├── decoder.h / decoder.cpp       # 预留文件
    ├── main.cpp                     # 演示入口待实现
    └── Project1.vcxproj
```

## 开发环境

- Windows + Visual Studio C++ 工具链。
- 工程配置使用 C++20、MSVC v145 与 Windows SDK 10.0。
- 当前头文件包含 `glm/glm/glm.hpp`；GLM 未随仓库提供，需要按本地目录结构配置头文件搜索路径，或在确认未使用后移除该依赖。
- 打开 `Project1/Project1.slnx` 查看工程。当前 `main.cpp` 为空，工程文件的源码项尚需补齐，因此暂不提供开箱即用的运行命令。

矩阵与神经网络计算正在用 C++ 标准容器手写，尚未接入深度学习框架。本次上传没有进行编译或运行验证。

## 后续计划

- 完善矩阵尺寸检查、K 转置和独立的 Q/K/V 权重。
- 将参数初始化与每次输入的前向计算分开，保留残差所需的输入。
- 完成因果掩码、稳定的逐行 Softmax 与注意力输出。
- 实现残差连接、FFN 和完整 Transformer Block。
- 增加演示入口、损失函数、反向传播与参数更新。
