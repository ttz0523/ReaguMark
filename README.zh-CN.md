# ReaguMark 中文说明

[English](README.md) · [预训练权重](PRETRAINED.md) · [示例数据来源](datasets_mini/README.md)

**ReaguMark: A Resolution-Agnostic Unified Watermarking Framework for Screen-Camera Distortion
Resistance**<br>
Yufeng Wu、Xin Liao、Baowei Wang、Han Fang、Guiling Wang<br>
发表于 *IEEE Transactions on Multimedia*，2026

仓库包含 30 位预训练模型、可微屏摄噪声层和小型示例数据集。装好依赖后，默认训练和评估都可以离线运行，支持 CPU 和 CUDA。

## 快速开始

在 Python 3.9 或以上版本的虚拟环境中执行以下命令。

```bash
git clone https://github.com/ttz0523/ReaguMark.git
cd ReaguMark
python -m pip install -e .
python evaluate.py
python train.py
```

也可以直接[下载 ZIP](https://github.com/ttz0523/ReaguMark/archive/refs/heads/main.zip)，解压后进入仓库根目录，执行最后三条命令。使用 GPU 时建议先安装适配本机的 PyTorch 和 torchvision。可用 `--device cpu` 指定 CPU。

| 命令 | 默认配置 | 运行内容 |
| --- | --- | --- |
| `python evaluate.py` | [evaluate_mini.json](configs/evaluate_mini.json) | 用公开权重对两张测试图嵌入水印、模拟屏摄并解码 |
| `python train.py` | [train_mini.json](configs/train_mini.json) | 从公开权重开始，用 4 张图微调一轮，用另外 2 张图验证 |
| `python -m unittest discover -s tests -v` | [测试代码](tests/) | 检查权重兼容性、噪声层、亮度统计量和编码器梯度 |

评估结果保存在 `outputs/evaluation_mini/`。`watermarked/` 存放水印图，`noised/` 存放模拟屏摄图，`metrics.csv` 和 `summary.json` 分别记录逐图指标与平均指标。PSNR 和 SSIM 比较原图与加噪前的水印图，误码率 `message_error_rate` 根据加噪后的解码结果计算。解码器直接接收浮点张量，保存的 PNG 仅供查看。

训练结果保存在 `outputs/screen_camera_<时间戳>/`。预览图按原图、水印图、模拟屏摄图排列。`checkpoints/` 包含最新的 `EC.pth` 和 `D.pth`。示例训练的批量大小为 1，缩放范围为 1× 至 1.25×，关闭了需要额外下载 AlexNet 权重的 LPIPS。示例指标仅用于检查代码运行情况。

## 屏摄噪声层

[ScreenShootingAdianAdder](reagumark/screen_camera.py) 位于隐式上采样器与解码器之间。该层先以短边为边长把水印图缩放为正方形，依次进行透视变换、亮度通道 AdaIN、摩尔纹混合和高斯加噪，最后恢复原始高宽。解码损失可以通过该层反向传播到编码器。

| 参数 | 公开权重对应的设置 |
| --- | --- |
| 四角坐标偏移 | ±2 像素 |
| 参考亮度均值与标准差的扰动系数 | [0.95, 1.05] 和 [0.98, 1.02] |
| 正片叠底与颗粒合并的不透明度 | 0.125 和 0.1 |
| 正片叠底分支的混合权重 | 在 [0.65, 0.75] 上均匀采样 |
| 高斯噪声方差 | 在 [−1, 1] 范围内加噪，方差为 0.001 |

## 使用自己的数据

配置路径以运行命令时的工作目录为基准。请在仓库根目录运行命令。完整训练使用以下目录结构。

```text
datasets/reagumark/
├── train/         # 训练宿主图
├── validation/    # 验证宿主图
├── test/          # 测试宿主图
├── styles/        # 用于提取亮度统计量的屏摄参考图
└── moire/         # 用于混合的摩尔纹纹理图
```

```bash
python train.py --config configs/train_screen_camera.json
```

[完整训练配置](configs/train_screen_camera.json) 使用 128 × 128 基础分辨率、30 位水印、1× 至 2× 缩放、批量大小 4 和 150 轮训练，启用 LPIPS。首次运行 LPIPS 可能需要下载 AlexNet 权重，建议使用 CUDA GPU。`--data-root` 控制训练和验证宿主图目录。噪声层的数据源单独配置，训练时修改 `model.noise`，评估时修改 `noise`。

```json
{
  "name": "screen_camera",
  "style_source": "datasets/reagumark/styles",
  "moire_dir": "datasets/reagumark/moire"
}
```

`style_source` 可以指向参考图目录或亮度统计文件。对含有成对图像的 [UHDM](https://github.com/CVMI-Lab/UHDM) 训练集，可用以下命令只提取屏摄图的亮度统计量。

```bash
python -m reagumark.prepare_styles path/to/UHDM/train datasets/reagumark/styles.json --pattern "*_moire.jpg"
```

随后将 `style_source` 设为 `datasets/reagumark/styles.json`。`moire_dir` 指向只包含摩尔纹纹理的目录。仓库随附 16 组亮度统计量和 8 张合成摩尔纹，详见[示例数据说明](datasets_mini/README.md)。

使用示例噪声素材评估自己的图片时，可直接指定输入与输出目录。

```bash
python evaluate.py --input path/to/images --output outputs/my_evaluation
```

可用 `--checkpoint path/to/EC.pth` 测试自己训练的权重，显存不足时调小评估配置中的 `query_chunk_size`。原有的无噪声配置继续保留。

```bash
python evaluate.py --config configs/evaluate_pretrained.json --input path/to/images
python train.py --config configs/train_identity.json --data-root path/to/dataset
```

论文引用信息见 [CITATION.cff](CITATION.cff)。摩尔纹混合方法可参考 [UniDemoiré](https://github.com/4DVLab/UniDemoire)。
