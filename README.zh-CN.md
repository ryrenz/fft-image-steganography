<h1 align="center">FFT Image Steganography</h1>

<p align="center">
  <em>把一整张彩色图像藏进另一张图像——用一条傅里叶频域分支，让载体图像更干净。</em>
</p>

<p align="center">
  <a href="./README.zh-CN.md">中文</a> · <a href="./README.md">English</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white" alt="Keras" />
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/scikit--image-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-image" />
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License" />
</p>

## 项目简介

图像隐写就是把一张图藏进另一张图。卷积编码器接收一张**载体图像**和一张同尺寸的**秘密图像**，输出一张看起来和载体一模一样的**含密图像**；解码器只拿到含密图像，就要把秘密图像还原出来。全部信息都在像素里——没有额外通道，没有文件头，也没有多余的字节。

难点在于载荷最终**落在图像的哪个位置**。纯空域网络会学着把秘密分散到细粒度的像素细节里，而这恰恰是有损信道最先丢掉的东西：JPEG 会把它量化掉，噪声会把它淹没，重采样会把它抹平。本项目在隐藏网络和提取网络里都加了一条**傅里叶频域分支**：先用 `tf.signal.fft2d` 对载体做变换，让秘密图像的特征通过各自的卷积栈混入实部谱和虚部谱，再变换回空域、与空域分支融合后送进输出层。频域通路给了编码器另一个安放载荷的地方，而融合层让它可以逐图选择用哪一条。

论文里的两个模型由同一套构造函数生成——传 `use_fft=False` 就会删掉频域分支，剩下一个纯空域 CNN，所以消融实验是一个开关参数，而不是一份复制出来的代码。在 Tiny ImageNet 上训练 64 轮，频域分支相比该基线带来了约 **+5.8 dB 的载体 PSNR 增益**。

> **来源与状态。** 这是 2022 年一篇本科毕业论文背后的代码，从旧电脑里翻出来后，把原本五份近似重复的 500 行脚本重构成了现在这个包。它是研究代码：可复现、有文档、也诚实地写清了自己的毛病（见 [已知问题](#已知问题)）——但它不是安全产品。隐写不等于加密，而且这里的方法从未针对现代隐写分析检测器做过评估。

## 实验结果

Tiny ImageNet，64×64 RGB，一张秘密图对一张载体图。载体保真度是在载体图像与含密图像之间测量的——数值越高，观察者越难看出异常。

| 训练轮数 | FFT SSIM ↑ | 基线 SSIM ↑ | FFT PSNR ↑ | 基线 PSNR ↑ | FFT MSE ↓ | 基线 MSE ↓ |
|---|---|---|---|---|---|---|
| 4 | 0.8026 | 0.7721 | 18.77 dB | 13.44 dB | 0.0147 | 0.0167 |
| 16 | 0.9253 | 0.8789 | 24.41 dB | 18.03 dB | 0.0045 | 0.0060 |
| **64** | **0.9407** | 0.9110 | **25.72 dB** | 19.93 dB | **0.0036** | 0.0040 |

频域分支在每一个检查点都领先，依次为 5.3 / 6.4 / 5.8 dB——差距在训练早期就拉开了，不是训练末期才出现的偶然现象。

> **这组数字是重算过的，不是照抄。** 2022 年的脚本把 PSNR 写成了
> `10·log₁₀(MAX/MSE)`，其中 `MAX = 255`，而图像已经归一化到 `[0, 1]`——两个错误叠加，
> 使每个数值都被固定放大了 `10·log₁₀(255) = 24.07 dB`；MSE 那一列则是对三个通道求和后
> 只除以 `H×W`。由于偏移量对每张图都是常数，上表的修正值就是原始测量减去 24.07 dB、
> MSE 除以 3。**两个模型之间的对比不受影响**（它们用的是同一个公式），但论文输出里的
> 绝对数值不应被引用。详见 [已知问题](#已知问题)。

频域模型的定性结果面板——依次为载体、秘密图、含密图，以及从干净、加噪、重压缩、旋转四种含密图像中还原出的秘密图，最后是逐像素差值图：

![频域模型定性结果](./docs/assets/fft-cnn-qualitative.png)

纯空域基线，列的含义完全相同。注意它含密图那一列的彩色条纹伪影：载荷就压在像素上，所以看得出来。

![基线定性结果](./docs/assets/cnn-baseline-qualitative.png)

<details>
<summary>训练损失曲线</summary>

| 频域分支 | 纯空域基线 |
|---|---|
| ![](./docs/assets/fft-cnn-loss.png) | ![](./docs/assets/cnn-baseline-loss.png) |

</details>

噪声、JPEG、旋转三种攻击下的鲁棒性数值这里**故意没有列出**：2022 年那版评估脚本把这些指标累加进了被反复复用的变量，打印出来的值不可信。聚合逻辑已经在 `fftsteg.evaluate` 里修好了，重新训练一遍就能得到干净的数据——详见 [已知问题](#已知问题)。

## 快速开始

### 环境要求

- Python 3.8–3.10（TensorFlow 2.7 在更新的版本上装不上）
- 约 750 MB 空闲磁盘：数据集下载包 237 MB，解压后约 475 MB
- 强烈建议使用支持 CUDA 的 GPU。当年的实验跑在 Windows 上的
  **CUDA 11.3 + cuDNN 8.2**，两者都从 NVIDIA 获取（[CUDA Toolkit 存档](https://developer.nvidia.com/cuda-toolkit-archive)、[cuDNN 存档](https://developer.nvidia.com/rdp/cudnn-archive)，需要免费账号）。
  如果你用的是别的 TensorFlow 版本，请查它的
  [官方测试通过的构建组合](https://www.tensorflow.org/install/source#gpu)
  去配对应的 CUDA/cuDNN，不要直接照搬这里的版本号。

除此之外没有任何需要手动准备的东西：依赖全在 [安装](#安装) 那几个文件里，数据集见下面的
[下载数据集](#下载数据集)。万一数据集没放到位就开跑，程序会直接报错，并把下载地址打印在错误信息里。

### 安装

```bash
git clone https://github.com/ryrenz/fft-image-steganography.git
cd fft-image-steganography
pip install -r requirements.txt
pip install -e .
```

如果目标不只是把代码跑起来，而是要复现论文里的数值，请直接用当年实验所在的那套环境——Python 3.8.12、TensorFlow 2.7.0，连 build string 都锁死：

```bash
conda env create -f environment.yaml && conda activate TF
# 或者只用 pip：
pip install -r requirements-lock.txt
```

<details>
<summary>三个依赖文件该用哪个？</summary>

| 文件 | 内容 | 什么时候用 |
|---|---|---|
| `requirements.txt` | 6 个直接依赖，只写最低版本 | 常规安装，想用较新的包 |
| `requirements-lock.txt` | 完整 `pip freeze`，所有传递依赖锁版本 | 复现论文结果 |
| `environment.yaml` | conda 快照，含 build string 和 CUDA 侧的包 | 在一台干净的 GPU 机器上复现 |

两份快照都来自一个和其他课程作业共用的环境，所以里面有本项目根本不会 import 的包。这里选择不做裁剪，以保证快照忠实于原状。国内网络下 conda 解析慢的话，把源换成镜像即可（`channel_alias: https://mirrors.aliyun.com/anaconda`），快照需要的 `intel` 频道那边也有。

</details>

### 下载数据集

```bash
curl -O http://cs231n.stanford.edu/tiny-imagenet-200.zip
unzip -q tiny-imagenet-200.zip
```

解压到仓库根目录即可——训练脚本默认就找 `./tiny-imagenet-200`。如果你的数据集统一放在别处，用 `--data-dir` 指过去。解压完 zip 就可以删了。

### 运行

```bash
# 训练频域模型，随后评估并把图表写入 ./runs/fft/
python -m fftsteg train --epochs 64 --batch-size 32

# 同一套架构，去掉频域分支
python -m fftsteg train --epochs 64 --batch-size 32 --no-fft
```

每次运行都会把 `encoder.h5`、`decoder.h5`、`loss.png`、`panel.png`、`error_histogram.png` 和 `metrics.json` 写进 `runs/fft/` 或 `runs/baseline/`，并打印这样一张表：

```
stage          SSIM   PSNR (dB)         MSE    px err
------------------------------------------------------
cover        <载体图像 vs. 含密图像>
secret       <秘密图像 vs. 还原出的秘密图像>
noise        <叠加高斯噪声之后>
jpeg         <JPEG 重压缩之后>
rotate       <旋转 45 度之后>
```

想不下载数据集就先确认环境没问题，可以直接打印网络结构：

```bash
python -m fftsteg summary          # 频域版本
python -m fftsteg summary --no-fft # 基线版本
```

## 功能说明

### 一套架构，两个版本

编码器和解码器都由同一个重复单元堆出来：3×3、4×4、5×5 三路卷积并行后拼接，让每个模块同时看到多种感受野尺寸。`use_fft` 负责开关频域分支，不需要复制模型代码里的任何一行。

```python
from fftsteg.models import build_stego_model

encoder, decoder, joint = build_stego_model((64, 64, 3), use_fft=True, beta=1.0)
```

`beta` 在联合损失 `‖C−C′‖² + β‖S−S′‖²` 中，用来权衡秘密图还原质量和载体不可感知性。

### 对抗式训练循环

每个 batch 走两步：先用联合模型更新编码器，此时解码器是**冻结**的；再单独用编码器当前的输出更新解码器。这样解码器追的是一个移动的目标，而不会对编码器的某一个快照过拟合；输入端的高斯噪声加 alpha-dropout 则阻止它去死记具体的像素值。

```python
from fftsteg.train import train

history = train(encoder, decoder, joint, secret, cover, imaginary, epochs=64)
```

### 内置鲁棒性评估

`fftsteg.evaluate` 会先算载体保真度和秘密图还原质量——包括深度隐写文献里常引用的 0-255 尺度逐像素误差——再把含密图像分别送过三种信道失真——高斯噪声、JPEG 重压缩、45° 旋转——然后逐个重新解码。旋转那一档会把参照的秘密图也旋转同样角度，这样指标衡量的才是载荷受到的破坏，而不是旋转本身。

```python
from fftsteg.evaluate import evaluate, format_report

report, images = evaluate(encoder, decoder, secret, cover, imaginary)
print(format_report(report))
```

### 传统基线，不依赖 TensorFlow

`fftsteg.classic_watermark` 实现了论文用来对照的非学习式傅里叶水印方案：用一个由图像尺寸播种的置换把水印打散到载体频谱上，按强度 `alpha` 叠加，提取时相减两张图的频谱即可。它只依赖 NumPy，导入时不会把 TensorFlow 一起拖进来。

```python
from fftsteg.classic_watermark import FourierWatermark

scheme = FourierWatermark(alpha=15.0)
stego = scheme.embed(cover, watermark)
recovered = scheme.extract(cover, stego)   # 非盲提取：必须有原图
```

"必须有原图"正是这组对照的意义所在——学习式解码器只需要含密图像本身。

### 测试

```bash
pytest
```

测试覆盖了各项指标和传统水印的往返一致性，全部只依赖 NumPy，一秒内跑完，也不需要 GPU。

## 已知问题

这些问题选择如实写出来而不是悄悄改掉，因为其中一部分直接关系到已发表的数据能不能被复现。

- **`fft2d` 变换的轴是错的。** `tf.signal.fft2d` 作用在输入张量的最后两个轴上。对 NHWC 张量来说，这两个轴是**宽度和通道**，而不是高度和宽度——所以网络看到的这个"二维频谱"，并不是信号处理意义上的图像频谱。这一点继承自原始实现，并且是**刻意保留**的：改掉它就等于换了一个模型，而上面那组结果是在它存在的前提下测出来的。请把它当作这个架构一条有据可查的特性，而不是关于二维图像频谱的结论。
- **2022 年那版指标聚合有 bug。** 鲁棒性指标被累加进了跨阶段复用的变量，还除以了错误的样本数，因此论文输出里打印的噪声 / JPEG / 旋转数值不可信。`fftsteg.metrics.score_pairs` 会独立计算每一个阶段。上面引用的载体保真度是原始评估里唯一原样存活下来的一组数字。
- **测试集被除以了 `2.` 而不是 `255.`**，出现在原始脚本的一部分里。它从未影响训练——测试集根本没被用到——但这里已经修正。
- **PSNR 算错了，而且错了两种。** 一部分脚本用 `20·log₁₀(MAX/√MSE)`，另一部分用
  `10·log₁₀(MAX/MSE)`——后者漏掉了定义里 `MAX` 上的平方。更要命的是两者都传了
  `MAX = 255`，而图像早已归一化到 `[0, 1]`。对产出论文数据的那几个脚本而言，净效果是
  每个数值被固定放大了 `10·log₁₀(255) = 24.07 dB`。上面的 [实验结果](#实验结果)
  已按此修正，论文原始输出没有。`fftsteg.metrics.psnr` 用的是
  `10·log₁₀(MAX²/MSE)`，`max_value` 默认 1.0，与数据尺度一致。
- **MSE 对三个通道求和，却只除以两个维度。** 原来的辅助函数除的是 `H×W` 而不是
  `H×W×C`，所以每一个报出来的 MSE 都是真实均值的三倍。上表和
  `fftsteg.metrics.mse` 均已修正。
- **水印提取存在符号错误。** 传统基线算的是 `original − watermarked`，导致写文件时所有还原值都被截断成 0。现已修正为 `watermarked − original`。
- **没有发布权重。** 只有训练代码和图表留了下来，没有可供下载的 checkpoint。

## 参与贡献

欢迎贡献！随时可以提 issue 或者 pull request。

目前最有价值的补充是：一套真正的隐写分析评估（这套方法从未针对训练过的检测器测试过）、一个修正了变换轴的频域版本并与原版做公平消融对比，以及公开的 checkpoint，好让别人不需要 GPU 也能验证结果。

如果你打算做比较大的改动，请先开一个 issue 讨论一下你想改什么。

## 许可证

[MIT](./LICENSE) © ryrenz
