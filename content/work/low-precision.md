---
title: 大模型低精度计算
weight: 3
label: LOW PRECISION
summary: 用 PyTorch 模拟低精度算子，分析权重、激活与累加精度对推理的影响。
tools: FP8 / FP4 · W4A16 · KV Cache
note: fp32_int
---
## 同一个线性层，误差来自哪里？

做大模型推理时，我会先把线性层里的三个问题分开：权重用什么格式保存，激活用什么精度参与乘法，部分和在什么位置舍入。只知道权重是 4 bit，还无法确定一次矩阵乘法的数值行为。

下面用一个小实验单独观察权重误差。为便于复现，采用每个输出通道一个缩放因子，整数范围取 −7 到 7，省略偏置。

```python
import torch
import torch.nn.functional as F

def weight_error(x, w):
    x, w = x.float(), w.float()
    scale = w.abs().amax(dim=1, keepdim=True) / 7
    scale = torch.where(scale == 0, 1.0, scale)
    q = (w / scale).round().clamp(-7, 7)
    y_ref = F.linear(x, w)
    y_sim = F.linear(x, q * scale)
    return (y_sim - y_ref).abs().max()
```

这里两次线性计算都使用浮点张量。实验只改变权重的取值，无法据此推断真实 INT4 内核的吞吐量。接下来还要分别改变激活格式、分组大小和累加方式，才能判断精度损失主要来自哪一步。

## 从矩阵乘法到稀疏注意力

在稀疏注意力里，我会分别检查检索和聚合。固定 TopK 索引，可以观察低精度 KV 对输出的影响。允许索引变化后，再比较不同查询选中的位置、注意力权重和最终输出。

我也关注预填充与逐词解码的差异。前者一次处理多个 token，后者反复读取权重和历史 KV。评估同一个压缩方案时，我会分别记录首个 token 的延迟、解码速度和缓存占用。
