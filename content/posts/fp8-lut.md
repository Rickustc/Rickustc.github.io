---
title: "FP8 查表算子：3 bit 怎么还原一个权重？"
date: 2026-12-14T18:56:00+08:00
draft: false
math: true
---

读到 Rubin 的 LUT-B 时，有两个问题很容易混在一起。表里存的是 FP8，为什么每个权重只用 3 bit？查表以后，权重又变回了 FP8，内存到底省在哪里？

## 用四个权重算一次点积

下面这段 Python 把离线量化和推理放在一起。离线时，给每个权重找一个索引。推理时，每取出一个索引就查一次表，直接把乘积加到 `partial` 里。

```python
codebook = [-1, -0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 1]
x = [2.0, 1.0, -1.0, 0.5]
w = [-1.90, -0.48, 0.54, 1.80]
s_a, s_b = 0.5, 2.0

# 离线量化权重：为每个归一化权重选择最近的码本值
indices = []
for weight in w:
    target = weight / s_b
    index = min(range(8), key=lambda i: abs(target - codebook[i]))
    indices.append(index)

# 演示用布局：第 k 个权重占第 3k 到 3k+2 位
packed = sum(index << (3 * k) for k, index in enumerate(indices))

# 模拟 LUT-B 点积：取出索引，查表，把乘积加入累加器
partial = 0.0
for k, activation in enumerate(x):
    index = (packed >> (3 * k)) & 0b111
    a_fp8 = activation / s_a
    b_fp8 = codebook[index]
    partial += a_fp8 * b_fp8

# 本例只有一个 K 分组，两边的 scale 可以在点积后统一乘
y_quant = partial * s_a * s_b
y_float = sum(a * b for a, b in zip(x, w))

print(indices, hex(packed))  # [0, 2, 5, 7] 0xf50
print(y_float, y_quant)      # -3.92 -4.0
```

这里的 `a_fp8` 和 `b_fp8` 是 Python 浮点数。本例中归一化后的激活和码本值都能用 E4M3 精确表示，所以省略了 FP8 转换。换一组输入时，直接除以 scale 不一定能得到 FP8 可表示的值。

## 0.54 怎么变成了 0.5？

先把权重除以 $s_b=2$，再找距离最近的表项。以第三个权重为例，$0.54/2=0.27$，最接近的表项是 0.25。它在码本中的索引是 5，写成 3 bit 就是 `101`。

| 权重 | 归一化后 | 索引 | 表项 | 还原权重 |
| ---: | ---: | :---: | ---: | ---: |
| −1.90 | −0.95 | 000 | −1 | −2 |
| −0.48 | −0.24 | 010 | −0.25 | −0.5 |
| 0.54 | 0.27 | 101 | 0.25 | 0.5 |
| 1.80 | 0.90 | 111 | 1 | 2 |

注意第一个权重。索引是 0，查到的表项却是 −1。**3 bit 只表示表项的位置**，还原权重时要用表项乘以 scale。

## 为什么右移 6 位后还要做按位与？

第一个索引放在最低三位。把 `[0, 2, 5, 7]` 从低位到高位依次写入，就得到 `0xf50`。按通常的二进制写法，最右边的三位对应第一个索引。

```python
packed = 0b111_101_010_000
# 第三个权重 k = 2，先跳过前两个索引
print(packed >> 6)             # 0b111101 = 61
print((packed >> 6) & 0b111)   # 0b101 = 5
```

右移后，第四个权重的索引 `111` 还在高位。`& 0b111` 只保留最低三位 `101`。这时用 5 去查表，读出的就是 0.25。

## 两个 scale 在哪里乘？

激活除以 $s_a=0.5$ 后变成 `[4, 2, -2, 1]`。循环中每次取一个表项，与对应的激活相乘。

| k | 归一化激活 | 表项 | 乘积 | partial |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4 | −1 | −4 | −4 |
| 1 | 2 | −0.25 | −0.5 | −4.5 |
| 2 | −2 | 0.25 | −0.5 | −5 |
| 3 | 1 | 1 | 1 | −4 |

这四项共用一对 scale，可以把两个因子提出求和号。

$$
\hat y = s_a s_b \sum_{k=0}^{3} (x_k/s_a) C_{I_k}
= 0.5 \times 2 \times (-4) = -4.
$$

这里 $s_a s_b$ 恰好等于 1，所以 `partial` 和 `y_quant` 相等。如果不同 K 分组的 scale 不同，就要先给各组的部分和乘上对应的 scale，再把各组结果相加。

用原始权重计算得到 $-3.92$，查表后的输出比它小了 $0.08$。

## 用 PyTorch 复现

下面用 `torch.bucketize` 一次找到四个索引。它使用相邻表项的中点作为分界线。例如 0.27 落在 0.1875 和 0.375 之间，对应索引 5。

```python
import torch
import torch.nn.functional as F

w = torch.tensor([-1.90, -0.48, 0.54, 1.80])
x = torch.tensor([2.0, 1.0, -1.0, 0.5])
s_a, s_b = 0.5, 2.0
lut = torch.tensor([-1, -0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 1])
lut = lut.to(torch.float8_e4m3fn).float()

midpoints = (lut[:-1] + lut[1:]) * 0.5
ids = torch.bucketize(w / s_b, midpoints)
shifts = 3 * torch.arange(4)
packed = (ids << shifts).sum()
unpacked = (packed >> shifts) & 0b111
assert torch.equal(unpacked, ids)

a_fp8 = (x / s_a).to(torch.float8_e4m3fn).float()
b_fp8 = lut[unpacked]
partial = a_fp8 @ b_fp8
y_quant = partial * s_a * s_b
decoded = b_fp8 * s_b

print(ids.tolist(), hex(packed.item()))  # [0, 2, 5, 7] 0xf50
print(decoded.tolist())  # [-2.0, -0.5, 0.5, 2.0]
print(x @ w, y_quant)    # tensor(-3.9200) tensor(-4.)
torch.testing.assert_close(y_quant, x @ decoded)
```

这里先转到 E4M3，再转回 FP32 做查表和点积。打包只用了一个 INT64 标量的低 12 位。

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


w_hat = fake_quant(w, "lut3", lut)
torch.testing.assert_close(w_hat, decoded)
```

原实验每 64 个元素一组，不足 64 个就补零。这里最大绝对值是 1.90，`block_scale(blocks, 1.)` 向上取到 2 的整数次幂，得到 2，恰好和手算的 `s_b` 相同。

这段代码模拟的是量化误差。它会生成完整的 `decoded` 张量，无法测出硬件融合查表的带宽收益。下面单独计算 vLLM 权重格式的存储开销。

## 表本身也占空间

如果真的只存上面四个权重，直接存 FP8 只需要 4 字节。光是那张 8 项的表就要 8 字节。查表能省空间，靠的是大量权重共用一张表。

以 [vLLM v0.35.0 的 LUT-B 实现](https://docs.vllm.ai/en/v0.35.0/api/vllm/model_executor/layers/quantization/utils/lut_b_utils/) 为例。权重矩阵的形状是 $[N,K]$，N 是输出通道数，K 是输入通道数。取 8 个输出通道，每个通道取连续的 64 个权重，一共 512 个权重。

这 512 个权重共用一张表。每个输出通道沿 K 维每 32 个权重使用一个 UE8M0 scale，所以一张表对应 16 个 scale。比如同一行的第 0 和第 32 个权重，即使索引都是 6，按上面的码本查出来也都是 0.5，但如果两组 scale 分别是 2 和 0.5，还原值就是 1 和 0.25。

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

如果在矩阵乘法消费权重时才解码，当前用到的表项参与计算后就可以复用临时空间。上面的 Python 循环展示了这种消费顺序，PyTorch 的 `fake_quant` 则会展开整份权重。

所以看一个查表算子时，除了看压缩文件有多大，还要看矩阵乘法前有没有一次完整的解压写回。前者决定权重能少存多少，后者直接影响推理时要搬运多少数据。至于能快多少，还得在相同矩阵形状和批大小下实测。

---

本文由 ChatGPT 根据此前的讨论整理。四元素算例使用手工选定的码本，实际分块与存储格式参考上文链接的 vLLM 实现。
