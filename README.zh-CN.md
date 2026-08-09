# ReaguMark 中文说明

本仓库是 ReaguMark 的精简发布版，包含训练、验证、测试框架和一组经过筛选的预训练权重。
数据集、实验输出图、跨设备实拍图、日志和私有噪声实现均未包含。

## 论文

**ReaguMark: A Resolution-Agnostic Unified Watermarking Framework for Screen-Camera Distortion
Resistance**<br>
Yufeng Wu、Xin Liao、Baowei Wang、Han Fang、Guiling Wang<br>
发表于 *IEEE Transactions on Multimedia*，2026

规范引用信息见英文 [README.md](README.md) 和 [CITATION.cff](CITATION.cff)。

## 环境安装

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e .
```

需要 Python 3.9 或更高版本。训练和高分辨率测试建议使用 CUDA GPU。

## 数据目录

```text
datasets/reagumark/
├── train/
├── validation/
└── test/
```

将 `configs/train_identity.json` 中的 `data.root` 指向该目录，或使用命令行覆盖。

## 训练与验证

```bash
python train.py --config configs/train_identity.json --data-root /path/to/dataset
```

默认基础分辨率为 128 × 128，消息长度为 30 bit，训练尺度为 1× 到 2×。每次运行会创建新的
时间戳输出目录，保存配置、CSV 指标、预览图和最新权重。

## 预训练测试

```bash
python evaluate.py \
  --config configs/evaluate_pretrained.json \
  --input /path/to/test/images \
  --output outputs/evaluation
```

测试会输出加水印图片、逐图指标和平均指标。预训练模型使用 128 × 128 基础分辨率与 30 bit
消息，并通过 LIIF 支持不同输出分辨率。显存不足时可减小 `query_chunk_size`。

权重文件大小和 SHA-256 校验值见 [PRETRAINED.md](PRETRAINED.md)。完整英文说明见
[README.md](README.md)。
