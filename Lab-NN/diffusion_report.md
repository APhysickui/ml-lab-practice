# 花卉条件扩散与 DDIM 采样对照

## 实验设计

将花种加入 DDPM 的噪声预测网络，测试它是否能利用正确类别降低去噪误差，以及在相同噪声下改变生成结果。随后复用条件模型权重，用确定性 DDIM 比较采样步数与速度。

- 数据使用课程提供的 2,588 张花图，统一缩放到 24×24。随机种子 0 对应 2,070 张训练图和 518 张验证图。
- 三个类别分别为 astilbe、bellflower 和 calendula。数据加载器把它们映射为 0、1、2。类别嵌入与时间步嵌入都是 64 维，在 12×12 特征图处把两者相加并广播到各空间位置。
- 使用 ROG 的 RTX 4070 Laptop GPU、PyTorch 2.13.0 和 CUDA 12.8。批大小为 32，Adam 学习率为 0.001，训练 150 轮，每次 DDPM 采样执行 300 步。每轮使用相同数量的训练图，验证图的时间步和高斯噪声用种子 43 固定。
- 比较标签时，让同一条件模型分别接收真实花种和另外两种错误花种。每张验证图的带噪输入、时间步和真实噪声在三次预测中相同，错误标签 MSE 是两次错误预测的平均值。

## 标签对噪声预测的影响

| 训练轮次 | 训练 MSE | 验证 MSE，正确标签 | 验证 MSE，错误标签 |
|---:|---:|---:|---:|
| 1 | 0.56587 | 0.34015 | 0.34291 |
| 50 | 0.13671 | 0.15263 | 0.15789 |
| 100 | 0.12949 | 0.13945 | 0.14495 |
| 150 | 0.11979 | 0.13126 | 0.13643 |

第 150 轮的验证 MSE 最低，保存这一轮的权重。正确标签的验证误差较错误标签低约 3.8%。训练用时 68.6 秒，计时从第 1 轮开始，到第 150 轮验证和保存完成为止。详细记录见 [训练指标](experiments/conditional_bonus_150/training_metrics.json)。

## 固定噪声的 DDPM 生成对照

图中每列使用相同的种子生成起始噪声与各步反向噪声。每个条件模型单元格只改变目标类别。使用课程必做部分的无条件权重作为定性参考，其训练预算为 1000 轮，条件模型为 150 轮。标签效应的定量结果来自上面的同一模型配对验证。

![同一列使用相同种子，比较无条件结果和三个花种](experiments/conditional_bonus_150/matched_seed_classes.png)

六组种子中，calendula 一行经常出现更集中的黄橙色区域。astilbe 和 bellflower 的颜色和轮廓有较大重叠，单张 24×24 的样图较难稳定区分这两类。

三类花各自的图从第 0 帧的纯噪声走到第 300 帧的生成结果。

![Astilbe 的 300 步去噪过程](experiments/conditional_bonus_150/denoising_astilbe.png)

![Bellflower 的 300 步去噪过程](experiments/conditional_bonus_150/denoising_bellflower.png)

![Calendula 的 300 步去噪过程](experiments/conditional_bonus_150/denoising_calendula.png)

## DDIM 采样步数对照

用同一条件模型和固定种子 7，对比确定性 DDIM 的 300、100、50 和 25 步。计时在本地 CPU 上完成，PyTorch 使用两个线程，每次生成三张图，预热一次后测三次取中位数。计时只包括采样。

| DDIM 步数 | 三张图采样时间中位数 |
|---:|---:|
| 300 | 0.792 秒 |
| 100 | 0.287 秒 |
| 50 | 0.113 秒 |
| 25 | 0.048 秒 |

![同一起始噪声下不同 DDIM 步数的三类样图](experiments/conditional_bonus_150/ddim_steps.png)

在这一组固定噪声中，25 步的样图仍保留了 300 步样图的大致颜色布局，单次采样耗时约为 300 步的 6.1%。该图提供一个种子的定性对照。详细记录见 [采样指标](experiments/conditional_bonus_150/sampling_metrics.json)。

## 扩展实验：训练预算、分辨率与类别引导

在同一 ROG 上继续训练小模型，并训练两档带残差块和跳跃连接的 U-Net。续训小模型从原 150 轮的权重出发，追加 16,000 次更新。两档 U-Net 分别从头训练 10,000 次更新，再从各自最佳 EMA 权重出发追加 6,000 次更新。续训重新初始化 AdamW，并将学习率设为 0.0003。

U-Net 将时间步和花种通过缩放与偏移注入多个卷积块。训练时随机水平翻转图片，并以 15% 的概率用空标签代替真实花种。生成时用 CFG 对比有标签和空标签的噪声预测，测试强度 1、1.5、2.5 和 4。所有新训练都用权重的指数移动平均（EMA）做验证和采样。与小模型的差异包含网络、增强和训练设置，本实验比较的是这些配置的整体表现。

保留原先的 2,070 张训练图。在原验证划分中排除三张与已纳入数据完全重复的图片后，评估用 515 张真实图。每个配置用 50 步 DDIM 生成每类 32 张图。对于同分辨率的配置，按同一顺序使用同一批初始噪声。评估分类器只在真实训练图上训练，所有模型的输出都统一缩到 24×24 再交给分类器。花种命中率表示分类器将样图判为目标花种的比例。按类计算的分类器特征 MMD 衡量样图与真实图的特征分布距离，越低越接近。多样性为同类样图两两归一化特征的平均距离。

五次训练使用 RTX 4070，总训练计时约 23.6 分钟。分类器在 515 张真实验证图上的准确率为 92.62%。下表列出关键配置，完整的 18 种配置及每类指标见 [首轮评估](experiments/diffusion_quality/evaluation.json) 和 [续训评估](experiments/diffusion_quality/evaluation_continued.json)。

| 模型与采样条件 | 花种命中率 | 特征 MMD ↓ | 类内多样性 |
|---|---:|---:|---:|
| 原 150 轮小模型 | 68.75% | 0.94852 | 0.69607 |
| 续训小模型 | 71.88% | 0.56260 | 0.67268 |
| 续训 24×24 U-Net，CFG 1.5 | 81.25% | **0.25374** | 0.70528 |
| 续训 24×24 U-Net，CFG 2.5 | **93.75%** | 0.33106 | 0.57531 |
| 续训 24×24 U-Net，CFG 4.0 | **93.75%** | 0.65734 | 0.49574 |
| 续训 48×48 U-Net，CFG 2.5 | 82.29% | 0.42912 | 0.70180 |
| 续训 48×48 U-Net，CFG 4.0 | 88.54% | 0.57525 | 0.60267 |

续训 24×24 U-Net 在同一份 24×24 去噪验证中的 MSE 从原小模型的 0.13343 降至 0.10892。这次评估中，CFG 1.5 的生成分布最接近真实验证集，CFG 2.5 的花种命中率更高。继续提高到 CFG 4.0 时命中率持平，MMD 增大，类内多样性也下降。样图里的黄橙色和蓝紫色随引导增强而更突出。

48×48 在续训后有所改善。CFG 2.5 的花种命中率从 70.83% 提高到 82.29%，特征 MMD 从 0.68461 降至 0.42912。花瓣结构随样本有明显差异。统一缩小后的各项指标适合比较花种和低分辨率特征，高分辨率细节以原尺寸样图辅助查看。

![续训后的 24×24 模型，采用四档引导强度](experiments/diffusion_quality/guidance_24_continued.png)

![续训后的 48×48 模型，采用四档引导强度](experiments/diffusion_quality/guidance_48_continued.png)

## 扩展到 16 类 Flower16

课程原 Kaggle 下载地址访问失败，训练改用公开再打包版本 `rahmabenhassine/flower-classification-final` v1。将包内的训练和验证文件合并为按花种分目录的 ImageFolder，并将原包的 `belflower` 统一为 `bellflower`。这 16 类的逐类 CRC32 和文件大小清单与 `supriyoain/flower-classification` 中相应类别完全一致。15,740 张 JPEG 全部能解码，课程自带 2,588 张图的 SHA-256 逐张匹配。再打包来源、总数量和压缩包校验值记录在[数据清单](experiments/diffusion_quality/unet48_flower16/dataset_manifest.json)。

沿用随机种子 0 划分 12,592 张训练图和 3,148 张验证图。从验证集中排除 9 张内容重复的图片后，以 3,139 张图计算验证损失。使用 RTX 4070 Laptop GPU，从头训练 48×48 条件 U-Net，批大小为 32，AdamW 学习率为 0.0008。20,000 次梯度更新约等于 50.8 轮，训练用时 12 分 51 秒。第 20,000 步的 EMA 权重达到本次训练最低验证 MSE 0.07428。见[训练日志](experiments/diffusion_quality/unet48_flower16/train.out)和[训练指标](experiments/diffusion_quality/unet48_flower16/metrics.json)。

在同一批验证图上固定带噪输入与时间步，分别输入正确花种、随机其他花种和空标签，得到噪声预测 MSE 0.07428、0.07497 和 0.07460。正确标签比随机错误标签低约 0.9%。[标签对照指标](experiments/diffusion_quality/unet48_flower16/conditioning_metrics.json)

以下样图使用同一套权重、固定起始噪声种子 7 和 CFG 2.5。每种花生成四张 48×48 图。采样对照仅变更 DDIM 步数，便于观察同一张图的颜色和轮廓随步数的变化。

本机 CPU 每次生成两张图，四种花的采样耗时中位数在 25、50、100 步时分别为 0.89、1.68、3.36 秒。这组样图中，三个步数的颜色和构图接近，部分样本的花瓣轮廓仍然模糊，部分花种的生成结果较难区分。[采样计时](experiments/diffusion_quality/unet48_flower16/sampling_metrics.json)

![16 种花各四张生成图](experiments/diffusion_quality/unet48_flower16/flowers_all_classes.png)

![同一批噪声的 25、50、100 步 DDIM 对照](experiments/diffusion_quality/unet48_flower16/ddim_steps_full.png)

![三种花从同一份噪声开始的去噪过程](experiments/diffusion_quality/unet48_flower16/denoising_full.png)

## 512×512 花卉照片与迁移学习

采用公开的 `segmind/tiny-sd` 基座（版本 `cad0bd7495fa6c4bcca01b19a723dc91627fe84f`，CreativeML Open RAIL-M）。它已有照片生成能力。在 Flower16 的 12,592 张训练图上训练一个完整 epoch，用 256×256 裁图学习交叉注意力的键和值的秩 4 LoRA 增量，冻结原模型。花种名映射到包含形态描述的英文提示。学习率 0.00012，批大小 8，共 1,574 步，训练 109,056 个参数。ROG RTX 4070 的训练循环耗时 442 秒。128 张固定验证图的潜空间噪声预测 MSE 从基座的 0.21785 降至 0.18242。生成使用 64×64 潜变量、25 步 DPM-Solver++ 和 CFG 7，由 VAE 解码为 512×512 图片。

旧模型使用上一轮改善后的 48×48 DDIM（限制干净图的预测范围，eta 0.5，CFG 2.5，50 步）。对旧模型、预训练基座和微调模型各生成 16 类 × 3 个种子（7、23、41），保留所有输出。两个潜空间模型使用相同提示、相同起始噪声。像素模型的噪声张量尺寸不同。基座对照已经能画出较清楚的花盘和花瓣，视觉细节的大幅改善在迁移到预训练模型时已经出现。

![同一种子下的旧模型、预训练基座和 Flower16 微调](experiments/diffusion_quality/tinysd_flower16/comparison.jpg)

![微调后 16 类固定种子样图](experiments/diffusion_quality/tinysd_flower16/all_classes.jpg)

以 ImageNet 预训练 MobileNetV3-Small 提取 160×160 图像特征，在相同的 Flower16 真实训练划分上拟合岭回归分类头。它在 3,139 张独立真实验证图上识别正确 2,762 张（88.0%）。旧模型、基座和 LoRA 的目标花种命中数分别为 21/48、27/48 和 26/48。微调降低了验证去噪误差，三种子实验中的分类命中数与基座相近。微调模型生成的雏菊和睡莲各命中 3/3，风铃草和鸢尾各为 0/3。分类命中数反映这个评估器对目标标签的判断，生成图片的细节可通过原图核对。[逐类统计](experiments/diffusion_quality/tinysd_flower16/recognition.json) · [训练记录](experiments/diffusion_quality/tinysd_flower16/metrics.json)

在本机 Lab-NN 目录运行以下命令。基座在 `../../pretrained/tiny-sd`；新增适配器在实验结果目录。`--base-only` 可以复现同一提示和同一种子下的基座对照。依赖使用 PyTorch、torchvision、Pillow、diffusers 0.35.2、transformers 4.53.3、safetensors 0.5.3。

```bash
../../.flower-env/bin/python -m experiments.flower_transfer --flower rose --seed 23
```

在另一台机器复现 512×512 扩展时，安装上述依赖和 `huggingface-hub` 后，从 `Lab-NN` 目录执行下列命令。使用已训练的模型生成图片，只需上述依赖、指定版本的 Tiny-SD 基座和提交包内的 LoRA 权重。重新训练 LoRA 或在真实验证集上评估花种识别率时，才需要 Flower16 图片和标签。

```bash
hf download segmind/tiny-sd --revision cad0bd7495fa6c4bcca01b19a723dc91627fe84f --local-dir ../../pretrained/tiny-sd
python -m experiments.flower_transfer --flower rose --seed 23
```

## 复现

从 Lab-NN 目录运行。训练需要课程花卉数据。采样对照需要必做部分的无条件权重。

无条件和条件 DDPM 都在模块导入时选定设备并创建噪声调度张量。若手动切换到 CPU 或另一块 GPU，请将模型、输入（含花种标签）、时间步和调度张量一并放到目标设备上。

```bash
python -u -m experiments.train_conditional_bonus --epochs 150 --output experiments/conditional_bonus_reproduction
python -m experiments.evaluate_diffusion_bonus experiments/conditional_bonus_reproduction
```

扩展实验使用下面的命令。输出目录取新名称，方便保留本次结果。

```bash
quality_run=experiments/diffusion_quality_reproduction
base_weights=experiments/conditional_bonus_150/Bestmodel_diffusion_conditional.pkl
python -m experiments.flower_diffusion_quality --kind compact --size 24 --steps 16000 --initial "$base_weights" --output "$quality_run/compact24"
python -m experiments.flower_diffusion_quality --kind unet --size 24 --steps 10000 --output "$quality_run/unet24"
python -m experiments.flower_diffusion_quality --kind unet --size 48 --steps 10000 --output "$quality_run/unet48"
python -m experiments.evaluate_flower_quality "$quality_run" --baseline "$base_weights"
python -m experiments.flower_diffusion_quality --kind unet --size 24 --steps 6000 --initial "$quality_run/unet24/ema.pth" --output "$quality_run/unet24_continued"
python -m experiments.flower_diffusion_quality --kind unet --size 48 --steps 6000 --initial "$quality_run/unet48/ema.pth" --output "$quality_run/unet48_continued"
python -m experiments.evaluate_flower_quality "$quality_run" --baseline "$base_weights" --continued
```

16 类数据按每个花种一个子目录整理后，通过 `--data-root` 指定目录。采样只需要输出目录内的权重和元数据。

```bash
python -m experiments.flower_diffusion_quality --kind unet --size 48 --steps 20000 \
  --data-root /path/to/flower16_data --output experiments/diffusion_quality_reproduction/unet48_flower16

model_dir=experiments/diffusion_quality/unet48_flower16
python -m experiments.sample_flowers --model-dir "$model_dir" --list-classes
python -m experiments.sample_flowers --model-dir "$model_dir" --flower tulip --count 4 --seed 7 --steps 50
```

[文件索引](FILE_INDEX.md)

## 参考文献

- Ronneberger, Fischer, and Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015. arXiv:1505.04597.
- Ho, Jain, and Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. arXiv:2006.11239.
- Song, Meng, and Ermon. *Denoising Diffusion Implicit Models*. ICLR 2021. arXiv:2010.02502.
- Ho and Salimans. *Classifier-Free Diffusion Guidance*. NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications. arXiv:2207.12598.
