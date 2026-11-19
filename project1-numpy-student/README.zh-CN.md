# 项目 1：复现最终项目的图像编码器

给定图片和已经训练好的模型参数 **theta（θ）**，使用 **NumPy 实现 OpenCLIP ViT-B-32 的前向计算**。计算结果必须在数值上与提供的参考结果一致。完成后的同一个编码器将用于最终项目 `szu_python_openclip` 的图像编码部分。本项目的模型参数已提供，任务是完成前向计算。

## 输入与输出

- `ImageEncoder` 的输入为经过所提供预处理流程的 float32 数组，形状为 **[B,3,224,224]**。
- 经过 12 个 Transformer 块后，内部图像 token 数组的形状为 **[B,50,768]**，包含 1 个 CLS token 和 49 个图块 token。
- 最终的**输出 token** 为 float32 数组，形状为 **[B,512]**。每张图片对应一行经过归一化的数值，这与最终项目中 `ImageEncoder.__call__` 的输出完全一致。

本作业中的“输出 token”指最终由 512 个数构成的一行。`last_tokens` 则专门指内部包含全部 50 行 token 的完整序列。

## 附件中的文件

解压附件并打开本目录。本说明中的命令默认在本目录运行。Python 根据脚本所在位置解析模型和图片文件的路径，因此运行时使用附件内的相对路径即可。

- `practice/project1_exercises.pdf` 包含 12 道 NumPy 练习题，题目未附答案。
- `lecture-demos/` 包含 NumPy 课堂示例和注明来源的本地猫咪图片。
- `transformer_steps.py` 是提供的简化 Transformer 块计算示例。
- `PPT-CODE-MAP.txt` 是当前 76 页课件与代码的对应表。
- `SOURCE-MANIFEST.json` 记录文件来源、SHA-256 校验值和打包时有意进行的调整。

作业需要安装 NumPy 和 Pillow。使用 imageio 的课堂示例还需要 imageio，附件的依赖清单已包含这三个包。

## 快速开始

使用 Python 3.9 或更新版本。安装好依赖后，可在 CPU 上使用本地提供的图片和权重离线完成计算。作业运行无需 GPU、PyTorch 或 OpenCLIP 软件包。

```bash
python -m pip install -r requirements.txt
python check.py --stage assets
python check.py --stage preprocess
python check.py --stage patches
```

原始 starter 中，前两项检查应当通过。后续检查会报告遇到的第一个尚未完成的 TODO。完成六组练习后，运行以下命令。

```bash
python check.py --stage all
python run.py --output output_tokens.npz
python run.py --images path/to/a.jpg path/to/b.png --output my_tokens.npz
```

如需从其他目录运行，可以使用脚本的完整路径。`run.py` 会按照输入图片的顺序保存图片 ID 和输出 token。

## 跟着课件理解计算过程

```bash
python transformer_steps.py
```

这个配套示例展示课件第 46–66 页中的计算，包括逐行均值、中心化、方差、归一化后的缩放与偏置、q/k/v、注意力分数、注意力系数、对值向量加权求和、注意力输出投影、两次残差相加以及 MLP。课件使用完整图像数组的形状，配套示例则打印一组较小规模的计算。

示例包含 **3 行 token、每行 4 个特征、1 个注意力头，以及宽度为 6 的 MLP 中间层**。示例使用专门构造的参数，便于显示所有数值。真实模型使用附件提供的已训练权重。显示结果保留两位小数，计算过程保留完整的 float32 精度。

将这些计算方法应用到 `image_encoder.py` 中的真实数组形状和 TODO。第二次归一化 Norm 2 的结果命名为 `u`，与作业编码器中的变量名一致。

简化示例使用二维数组，所以 `k.T` 会交换它的两个轴。真实模型中的 k 是四维数组，应只交换最后两个轴，并保留图片和注意力头的分组。多头的轴组织方式需要独立学习并实现，配套示例集中展示单头计算。

真实模型始终使用提供的图像参数和参考输出。原始 starter 中六组需要完成的练习均留有待实现内容。

课件第 67–70 页将最终输出过程拆成 CLS 选择、CLS 后归一化、输出投影和单位长度缩放。第 71–73 页汇总编码器接口要求、六组实现任务、课堂命令和数值检查。第 74–76 页介绍如何在最终项目中复用代码，以及如何扩展到文本。当前课件共 76 页。

## 需要实现的内容

作业代码仅编辑 **`image_encoder.py`**。每组练习可能包含多个标记步骤。

| 练习 | 方法 | 要求 |
| --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | 将 [B,3,224,224] 转为 [B,49,3072]，保持图块顺序 |
| TODO-02 | `MultiHeadAttention.split_heads` | 将 [B,N,D] 转为 [B,H,N,D/H] |
| TODO-03 | `MultiHeadAttention.__call__` | 计算注意力分数、对值向量加权求和、合并注意力头并完成输出投影 |
| TODO-04 | `TransformerBlock.__call__` | 完成注意力与 MLP 计算，以及两次残差相加 |
| TODO-05 | `ImageEncoder.embed` | 完成图块投影、拼接 CLS 和添加学习到的位置向量 |
| TODO-06 | `ImageEncoder.__call__` | 选择 CLS、应用后归一化、执行投影并生成最终输出 |

使用 NumPy 数组运算、索引、reshape/transpose、矩阵乘法、归约和广播完成任务。多头的轴组织方式需要独立学习，激活函数和将注意力分数转换为系数的函数已经提供。

## 已提供的内容

- `preprocess_image.py` 提供与参考实现一致的缩放、中心裁剪和像素归一化。
- `helpers.py` 提供 LayerNorm、精确 GELU、注意力系数转换和向量缩放。
- `runtime.py`、`run.py`、`check.py` 提供资源加载、命令行入口和参考结果检查。
- `weights/image_encoder.npz` 包含最终模型的 **152 个图像参数张量**，保留原始张量名称、形状和 float32 数值。最终项目的文本权重由其完整模型附件提供。
- `config.json` 和 `weights/manifest.json` 提供准确的模型结构和校验信息。
- `assets/images/` 和 `assets/images.json` 提供 10 张本地图片及其固定 ID 和来源信息。
- `assets/reference_outputs.npz` 按图片 ID 的顺序保存独立生成的 FP32 各阶段数组和最终输出数组。

配置文件描述的是这套固定权重对应的模型。实现时应遵循提供的权重形状和接口，配置数字与对应参数必须匹配。

## 数值检查

`check.py` 将结果与独立的 Torch FP32 前向计算结果以及最终项目的教师参考结果比较。学生实现使用 NumPy。匹配要求包括形状一致、所有数值有限、数据类型为 float32，并满足以下误差条件。

```text
abs(actual-reference) <= atol + rtol*abs(reference)
```

最终输出 token 的容差为 **atol=2e-5、rtol=2e-4**，内部 token 的容差为 **atol=2e-4、rtol=2e-4**，预处理检查的绝对容差为 **atol=2e-6**。检查会打印最大绝对误差和平均绝对误差。`batch` 检查会调整图片顺序并重复图片，验证批处理结果。

可以按照实现顺序使用以下命令。

```bash
python check.py --stage patches
python check.py --stage tokens
python check.py --stage block0
python check.py --stage last_tokens
python check.py --stage output
python check.py --stage batch
```

可以通过只读方式查看参考数组。

```python
import numpy as np
with np.load("assets/reference_outputs.npz", allow_pickle=False) as ref:
    print(ref["ids"])
    print(ref["last_tokens"].shape)    # (10,50,768)
    print(ref["output_tokens"].shape)  # (10,512)
```

`PPT-CODE-MAP.txt` 将课件中的代码片段对应到原始 starter 的具体行号。

读取各阶段的中间数组，定位**最先**出现差异的阶段。参考数组供调试比较，编码器应从输入图片和模型权重完成计算，并支持其他图片和批大小。作业要求禁止将参考数组作为编码器输入或直接返回缓存的参考结果。

## 模型的重要约定

1. 图块大小为 32×32，224/32 得到 7×7 个图块。每个图块按 C、H、W 的顺序展平。
2. 图块投影使用 `patch_weight.T`，并且没有偏置项。
3. 注意力和 MLP 的线性权重按 **[out,in]** 存储，计算时使用 `weight.T`。
4. `visual.proj` 已按 **[in,out] = [768,512]** 存储，直接使用原矩阵进行投影。
5. 使用提供的精确 GELU 和归一化 epsilon。前向计算期间，模型参数保持固定。
6. 图像 Transformer 块包含两次残差相加，其结构中没有 LayerScale 参数。

## 提交要求

提交完成后的 `image_encoder.py`、一份简短的运行说明 README，以及报告。报告需要包含各阶段的数值误差，并解释一次数组形状变化和一个已修复的错误，同时说明自己的贡献和使用过的辅助资源。

提交材料中应省去课程已提供的大型参数文件和参考数据。评分按照课程规定的代码 30%、报告 70% 执行，面试安排和截止时间以课程公告为准。

## 在最终项目中复用

在单独发放的最终项目附件中，将完成后的 `image_encoder.py` **和提供的 `helpers.py`** 复制到 `clip.py`、`text_encoder.py` 所在目录。路径以该附件解压后的目录为基准。

`ImageEncoder(weights)`、`LayerNorm` 和 `TransformerBlock(weights,prefix,heads)` 应保持规定的接口。提供的可选因果注意力开关用于兼容后续的文本编码部分。

最终项目还会提供完整的图像与文本模型权重，以及分词器。运行最终多模态模型时，应使用该完整权重文件；本作业提供的权重仅涵盖图像编码部分。
