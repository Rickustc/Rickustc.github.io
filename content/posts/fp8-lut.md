---
title: "FP8 查表算子：3 bit 怎么还原一个权重？"
date: 2026-12-14T18:56:00+08:00
draft: false
math: true
---

读到 Rubin 的 LUT-B 时，有两个问题很容易混在一起。表里存的是 FP8，为什么每个权重只用 3 bit？查表以后，权重又变回了 FP8，内存到底省在哪里？

先看一行解码代码。

```python
idx = (packed >> 6) & 0b111
```

这里取出来的是第 3 个权重在表里的位置。要知道这个权重是多少，还得知道它用哪张表、乘哪个 scale。

## 先算四个权重

假设一个输出通道里有四个权重，取值为 `[-1.9, 0.9, 3.1, 0.1]`。为了方便手算，先给定一张含 8 个 E4M3 数值的表，令这四个权重共用的 scale 为 2。

```python
# 索引      0   1     2  3    4  5    6  7
codebook = [-2, -1, -0.5, 0, 0.5, 1, 1.5, 2]
```

以 3.1 为例。先除以 2，得到 1.55。表里离它最近的是 1.5，在第 6 号位置。于是存下二进制的 `110`。解码时反过来，读出 6，查到 1.5，再乘以 2，得到 3。

| 原权重 | 除以 scale | 索引 | 表项 | 还原值 |
| ---: | ---: | :---: | ---: | ---: |
| −1.9 | −0.95 | 001 | −1 | −2 |
| 0.9 | 0.45 | 100 | 0.5 | 1 |
| 3.1 | 1.55 | 110 | 1.5 | 3 |
| 0.1 | 0.05 | 011 | 0 | 0 |

这里有个细节。索引 `011` 是 3，对应的权重却是 0。假如直接把索引当整数乘以 scale，就会算出 6。**索引的数值只决定访问哪个表项。** 换一张表，同样的三个比特可以对应另一个数。

给定码本 $C$ 和正的缩放因子 $s$，编码和解码分别为

$$
I_i = \mathop{\arg\min}_{j \in \{0,\ldots,7\}} |w_i/s-C_j|,
\qquad \hat w_i = s C_{I_i}.
$$

固定一张表和一个 scale 后，一个权重只有 8 个候选值。FP8 决定这 8 个值能选在哪里。比如上面的表，在 −2 和 −1 之间隔了 1，在 −1 和 −0.5 之间只隔了 0.5。

## 为什么要右移 6 位

把四个索引从低位到高位依次放在一起。写成二进制时，最低位在右边，所以最右边的 `001` 对应第一个权重。

```python
packed = 0b011_110_100_001
# 右移 6 位，跳过前两个索引
# 0b011_110_100_001 >> 6  = 0b011_110
# 0b011_110 & 0b000_111   = 0b000_110
```

只右移会得到十进制的 30，因为第四个索引也还在。再和 `0b111` 做按位与，就只剩下最低三位，结果是 6。对从 0 开始编号的第 i 个元素，右移位数就是 `3 * i`。

## 查完表，接着做一次内积

设输入是 `[2, -1, 3, 4]`，这一行还原后的权重是 `[-2, 1, 3, 0]`。忽略 bias，输出为

$$
2\times(-2)+(-1)\times1+3\times3+4\times0=4.
$$

用原权重计算，结果是 5。可以把误差逐项算出来。第三个权重只差了 −0.1，乘上输入 3 后，对输出的影响是 −0.3。第四个权重被量化成 0，对输出的影响则是 −0.4。

## 用 PyTorch 复现

之前做稀疏注意力实验时，`compare.py` 里处理 3 bit 查表的核心是这几行。先用前面给定的 scale 和码本，逐步看一下每个张量的值。

```python
import torch
import torch.nn.functional as F

w = torch.tensor([-1.9, 0.9, 3.1, 0.1])
x = torch.tensor([2., -1., 3., 4.])
blocks = w.reshape(1, 4)
scale = torch.tensor([[2.]])
lut = torch.tensor([-2., -1., -0.5, 0., 0.5, 1., 1.5, 2.])
lut = lut.to(torch.float8_e4m3fn).float()

midpoints = (lut[:-1] + lut[1:]) * 0.5
ids = torch.bucketize(blocks / scale, midpoints)
decoded = lut[ids] * scale

print(ids.tolist())       # [[1, 4, 6, 3]]
print(lut[ids].tolist())  # [[-1.0, 0.5, 1.5, 0.0]]
print(decoded.tolist())   # [[-2.0, 1.0, 3.0, 0.0]]
print(x @ w, F.linear(x, decoded))  # 约 5 和 4
```

为什么用 `torch.bucketize`？把 8 个有序表项两两取相邻中点，就得到 7 条分界线。

```text
[-1.5, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75]
```

仍然看第三个权重。3.1 除以 2 得到 1.55，落在 1.25 和 1.75 之间。它左边有 6 条分界线，所以索引是 6。真正查表发生在 `lut[ids]` 这一步。码本先转到 E4M3 再转回 FP32，保留了 E4M3 的舍入结果，也方便在 CPU 上做索引和乘法。

`ids` 默认是 INT64 张量。想验证前面的 3 bit 位序，可以继续执行下面这几行。

```python
shifts = 3 * torch.arange(4)
packed = (ids[0] << shifts).sum()
unpacked = (packed >> shifts) & 0b111
print(f"{packed.item():012b}")  # 011110100001
assert torch.equal(unpacked, ids[0])
```

这里用一个 INT64 标量的低 12 位演示打包。不能用这个标量实际占用的字节数估算压缩率。

## 换成之前的分组查表代码

下面保留了原实验中的分组、scale 计算和 `fake_quant` 函数。接着运行上面的代码即可。只看查表路径时，关注 `kind == "lut3"` 这个分支。

```python
GROUP = 64
E4 = torch.float8_e4m3fn


def groups(x):
    x = x.float()
    padded = F.pad(x, (0, (-x.shape[-1]) % GROUP))
    return padded.reshape(*x.shape[:-1], -1, GROUP)


def block_scale(blocks, maximum):
    peak = blocks.abs().amax(-1, keepdim=True)
    peak = torch.where(peak == 0, maximum, peak)
    return torch.exp2(torch.ceil(torch.log2(peak / maximum)))


def fake_quant(x, kind, lut=None):
    blocks = groups(x)
    if kind == "int8":
        scale = blocks.abs().amax(-1, keepdim=True) / 127
        scale = torch.where(scale == 0, 1., scale)
        decoded = (blocks / scale).round().clamp(-127, 127) * scale
    elif kind == "e4m3":
        scale = block_scale(blocks, 448.)
        decoded = (blocks / scale).clamp(-448, 448).to(E4).float() * scale
    elif kind == "lut3":
        scale = block_scale(blocks, 1.)
        midpoints = (lut[:-1] + lut[1:]) * 0.5
        ids = torch.bucketize(blocks / scale, midpoints)
        decoded = lut[ids] * scale
    else:
        raise ValueError(kind)
    return decoded.flatten(-2)[..., :x.size(-1)].contiguous()


# 与前面的四元素算例对齐
w_hat = fake_quant(w, "lut3", lut / 2)
print(w_hat)  # tensor([-2., 1., 3., 0.])
torch.testing.assert_close(w_hat, decoded[0])
```

这里为什么传 `lut / 2`？原实验按最后一维每 64 个元素分组，不足 64 个就补零。这个例子的最大绝对值是 3.1，`block_scale(blocks, 1.)` 把它向上取到 2 的整数次幂，得到 4。前面手算用的 scale 是 2，所以要把码本同时缩小一半，才能保持候选权重不变。

例如索引 6 原来对应 $1.5\times 2=3$，现在对应 $0.75\times 4=3$。这一步只用来对齐两个例子。原实验用独立的 KV 样本拟合码本，推理时直接传入拟合好的表。

这段代码模拟的是量化误差。它会生成完整的 `decoded` 张量，无法测出硬件融合查表的带宽收益。下面单独计算 vLLM 权重格式的存储开销。

## 表本身也占空间

如果真的只存上面四个权重，直接存 FP8 只需要 4 字节。光是那张 8 项的表就要 8 字节。查表能省空间，靠的是大量权重共用一张表。

以 [vLLM v0.35.0 的 LUT-B 实现](https://docs.vllm.ai/en/v0.35.0/api/vllm/model_executor/layers/quantization/utils/lut_b_utils/) 为例。权重矩阵的形状是 $[N,K]$，N 是输出通道数，K 是输入通道数。取 8 个输出通道，每个通道取连续的 64 个权重，一共 512 个权重。

这 512 个权重共用一张表。每个输出通道沿 K 维每 32 个权重使用一个 UE8M0 scale，所以一张表对应 16 个 scale。比如同一行的第 0 和第 32 个权重，即使索引都是 6，查出来也都是 1.5，但如果两组 scale 分别是 2 和 0.5，还原值就是 3 和 0.75。

| 存储内容 | 计算 | 字节数 |
| --- | --- | ---: |
| 索引 | 512 × 3 bit | 192 |
| E4M3 码本 | 8 × 1 字节 | 8 |
| UE8M0 缩放因子 | 8 × 2 × 1 字节 | 16 |
| 合计 | 512 个权重 | 216 |

平均每个权重占 $216\times8/512=3.375$ bit。只比较这块数据与 512 字节的裸 FP8 权重，少了 296 字节，约 57.8%。这个数字没有计入额外的布局填充。

## 解码后还要不要再存一份 FP8？

这取决于查表发生在哪里。

如果先用一个独立算子把全部索引展开成 FP8，写回显存，再启动矩阵乘法去读，前面这块数据就要额外写入和读出各 512 字节。如果原来的压缩数据也保留，两份数据还会同时占用显存。

如果在矩阵乘法消费权重时才解码，当前用到的表项参与计算后就可以复用临时空间。这与上面 PyTorch 先生成完整的 `decoded` 再调用 `F.linear` 的执行方式不同。

所以看一个查表算子时，除了看压缩文件有多大，还要看矩阵乘法前有没有一次完整的解压写回。前者决定权重能少存多少，后者直接影响推理时要搬运多少数据。至于能快多少，还得在相同矩阵形状和批大小下实测。

---

本文由 ChatGPT 根据此前的讨论整理。四元素算例使用手工选定的码本，实际分块与存储格式参考上文链接的 vLLM 实现。
