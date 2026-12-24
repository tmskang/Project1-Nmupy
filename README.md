# 项目 1：用 NumPy 复现 OpenCLIP 图像编码器

本仓库完成课程项目 1。给定图片和已经训练好的 OpenCLIP ViT-B-32 图像参数，使用 **NumPy** 实现前向计算，输出与参考结果数值一致的图像向量。

编码器把预处理后的图片 `[B, 3, 224, 224]` 转成最终输出 token `[B, 512]`。每张图片对应一行经过 L2 归一化的 512 维向量。内部序列 `last_tokens` 的形状为 `[B, 50, 768]`，包含 1 个 CLS token 和 49 个图块 token。

学生实现集中在 `project1-numpy-student/image_encoder.py`。LayerNorm、精确 GELU、注意力系数、预处理和检查脚本由课程提供。

## 已完成的实现

| 练习 | 方法 | 作用 |
| --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | 将 `[B, 3, 224, 224]` 切成 `[B, 49, 3072]`，图块按从左到右、从上到下排列 |
| TODO-02 | `MultiHeadAttention.split_heads` | 将 `[B, N, D]` 拆成 `[B, H, N, D/H]` |
| TODO-03 | `MultiHeadAttention.__call__` | 计算注意力分数、加权求和、合并多头并做输出投影 |
| TODO-04 | `TransformerBlock.__call__` | 完成注意力、MLP 和两次残差相加 |
| TODO-05 | `ImageEncoder.embed` | 图块投影、拼接 CLS、加上学习到的位置向量 |
| TODO-06 | `ImageEncoder.__call__` | 取出 CLS，做后归一化和 768→512 投影，再缩放到单位长度 |

计算时遵循课程约定：

1. 图块大小为 32×32，224/32 得到 7×7 个图块；每个图块按 C、H、W 展平。
2. 图块投影使用 `patch_weight.T`，没有偏置。
3. 注意力和 MLP 的线性权重按 `[out, in]` 存储，计算时使用 `weight.T`。
4. `visual.proj` 已按 `[in, out] = [768, 512]` 存储，投影时直接使用原矩阵。
5. 使用课程提供的精确 GELU 和 LayerNorm epsilon。
6. 图像 Transformer 块包含两次残差相加，没有 LayerScale。

## 目录说明

```text
.
├── README.md
├── .gitignore
└── project1-numpy-student/
    ├── image_encoder.py      # 本作业实现
    ├── helpers.py            # LayerNorm、GELU、注意力系数、单位向量
    ├── preprocess_image.py   # 缩放、中心裁剪、通道归一化
    ├── runtime.py            # 加载权重和图片
    ├── run.py                # 命令行编码入口
    ├── check.py              # 分阶段数值检查
    ├── transformer_steps.py  # 课件配套的小型 Transformer 示例
    ├── config.json
    ├── requirements.txt
    ├── README.md             # 课程英文说明
    ├── README.zh-CN.md       # 课程中文说明
    ├── weights/              # 本地放置 image_encoder.npz
    └── assets/               # 本地放置课程图片和参考数组
```

课程提供的大型参数文件、参考数组和图片未纳入本仓库。运行前需要从原始课程资料把它们补到 `project1-numpy-student/` 下：

- `weights/image_encoder.npz`
- `assets/images.json`
- `assets/manifest.json`
- `assets/images/`
- `assets/reference_outputs.npz`

`weights/manifest.json` 已随代码提交，用于核对 152 个图像参数张量。

## 环境准备

使用 Python 3.9 或更新版本。计算在 CPU 上完成，无需 GPU、PyTorch 或 OpenCLIP 软件包。

```bash
cd project1-numpy-student
python -m pip install -r requirements.txt
```

依赖包括 NumPy、Pillow，以及课堂示例使用的 imageio。

## 运行方式

以下命令默认在 `project1-numpy-student/` 目录执行。

先确认课程资源齐全，再按实现顺序做数值检查：

```bash
python check.py --stage assets
python check.py --stage preprocess
python check.py --stage patches
python check.py --stage tokens
python check.py --stage block0
python check.py --stage last_tokens
python check.py --stage output
python check.py --stage batch
python check.py --stage all
```

完整通过时，`check.py --stage all` 会依次打印 `assets`、`preprocess`、`patches`、`tokens`、`block0`、`last_tokens`、`output`、`batch` 八项 `PASS`。

对默认十张课程图片编码：

```bash
python run.py --output output_tokens.npz
```

对指定图片编码：

```bash
python run.py --images path/to/a.jpg path/to/b.png --output my_tokens.npz
```

`run.py` 按输入顺序保存图片 ID 和输出 token。输出文件中的 `ids[i]` 与 `output_tokens[i]` 一一对应。

查看课件配套的小型计算示例：

```bash
python transformer_steps.py
```

## 数值检查结果

`check.py` 将 NumPy 前向结果与独立的 FP32 参考数组比较。匹配条件为形状一致、数值有限、数据类型为 float32，并满足：

```text
abs(actual - reference) <= atol + rtol * abs(reference)
```

最终输出 token 使用 `atol=2e-5`、`rtol=2e-4`；内部 token 使用 `atol=2e-4`、`rtol=2e-4`；预处理使用 `atol=2e-6`。

本地完整检查结果如下：

```text
assets       PASS: 152 matching visual tensors and ten image/reference pairs
preprocess   PASS shape=(10, 3, 224, 224) max_abs=0.000e+00 mean_abs=0.000e+00
patches      PASS shape=(2, 49, 3072)     max_abs=0.000e+00 mean_abs=0.000e+00
tokens       PASS shape=(2, 50, 768)      max_abs=4.578e-05 mean_abs=1.321e-06
block0       PASS shape=(2, 50, 768)      max_abs=6.109e-06 mean_abs=3.322e-07
last_tokens  PASS shape=(2, 50, 768)      max_abs=4.101e-05 mean_abs=2.748e-06
output       PASS shape=(10, 512)         max_abs=5.960e-07 mean_abs=8.427e-08
batch        PASS shape=(3, 512)          max_abs=4.657e-07 mean_abs=7.892e-08
```

参考数组只用于 `check.py` 调试比较。编码器从输入图片和模型权重完成计算，并支持其他图片和批大小。

## 更多说明

课程原始作业说明见：

- [project1-numpy-student/README.zh-CN.md](project1-numpy-student/README.zh-CN.md)
- [project1-numpy-student/README.md](project1-numpy-student/README.md)

完成后的 `image_encoder.py` 与课程提供的 `helpers.py` 可按原接口复用到最终项目的图像编码部分。最终多模态模型需要使用该项目单独发放的完整图像与文本权重。
