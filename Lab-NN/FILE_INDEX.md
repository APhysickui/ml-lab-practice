# Lab-NN 文件索引

## 必做实验

| 实验 | 训练日志 | 模型权重 | 最终图片 |
|---|---|---|---|
| MLP 自编码器 | [训练](log/train_MLPAE.out) | [权重](model/Best_MLPAE.pth) | [训练集](vis/train_MLPAE.png) · [验证集](vis/valid_MLPAE.png) |
| 卷积自编码器 | [SGD](log/train_AE_SGD.out) · [Adam](log/train_AE.out) | [权重](model/Best_AE.pth) | [训练集](vis/train_AE.png) · [验证集](vis/valid_AE.png) · [随机生成](vis/random_images_AE.png) |
| VAE | [训练](log/train_VAE.out) | [权重](model/Best_VAE.pth) | [训练集](vis/train_VAE.png) · [验证集](vis/valid_VAE.png) · [随机生成](vis/random_images_VAE.png) |
| 无条件 DDPM | [1000 轮训练](log/train_diffusion.out) | [权重](model/BestModel_diffusion.pkl) | [300 步去噪](vis/random_images_diffusion.png) |

[课程提交要求](README.md#提交格式)

可视化脚本读取本仓库中的 `Best_*.pth`。DDPM 使用 `BestModel_diffusion.pkl`。

## Bonus 与对照实验

按[报告中的步骤](diffusion_report.md#512512-花卉照片与迁移学习)准备基座后，在 Lab-NN 目录运行 `python -m experiments.flower_transfer --flower rose --seed 23`。[三模型对照](experiments/diffusion_quality/tinysd_flower16/comparison.jpg) · [16 类样图](experiments/diffusion_quality/tinysd_flower16/all_classes.jpg) · [微调权重](experiments/diffusion_quality/tinysd_flower16/adapter.safetensors)

| 内容 | 文件 |
|---|---|
| Bonus 报告 | [diffusion_report.md](diffusion_report.md) |
| ROG 条件 DDPM 正式训练，150 轮 | [训练记录](experiments/conditional_bonus_150/training_metrics.json) · [正式权重](experiments/conditional_bonus_150/Bestmodel_diffusion_conditional.pkl) · [六组固定噪声对照](experiments/conditional_bonus_150/matched_seed_classes.png) |
| 三类花的去噪过程 | [Astilbe](experiments/conditional_bonus_150/denoising_astilbe.png) · [Bellflower](experiments/conditional_bonus_150/denoising_bellflower.png) · [Calendula](experiments/conditional_bonus_150/denoising_calendula.png) |
| DDIM 采样步数对照 | [耗时记录](experiments/conditional_bonus_150/sampling_metrics.json) · [不同步数的样图](experiments/conditional_bonus_150/ddim_steps.png) |
| 生成画质扩展实验 | [18 种配置的首轮和续训评估](experiments/diffusion_quality/) · [24×24 续训对照图](experiments/diffusion_quality/guidance_24_continued.png) · [48×48 续训对照图](experiments/diffusion_quality/guidance_48_continued.png) |
| Flower16 条件 U-Net，48×48 | [权重](experiments/diffusion_quality/unet48_flower16/ema.pth) · [训练日志](experiments/diffusion_quality/unet48_flower16/train.out) · [16 类样图](experiments/diffusion_quality/unet48_flower16/flowers_all_classes.png) · [DDIM 对照](experiments/diffusion_quality/unet48_flower16/ddim_steps_full.png) · [去噪过程](experiments/diffusion_quality/unet48_flower16/denoising_full.png) |
| VAE 分辨率对照 | [指标](experiments/vae_resolution_results/metrics.json) · [重建图](experiments/vae_resolution_results/reconstructions.png) · [生成图](experiments/vae_resolution_results/fixed_noise_samples.png) |

## 训练过程图

- 无条件 DDPM 每 10 轮的采样图放在 [ddpm_training_progress](experiments/ddpm_training_progress/)。

## 运行入口

- MLP、卷积 AE 和 VAE 共用 [train_script.py](train_script.py)、[visualization.py](visualization.py) 和 [训练循环](utils/train.py)。卷积 AE 与 VAE 的随机生成入口是 [random_generation.py](random_generation.py)。
- 无条件 DDPM 用 [diffusion.py](diffusion.py)。条件模型的定义和短测入口在 [diffusion_conditional.py](diffusion_conditional.py)，正式训练用 [train_conditional_bonus.py](experiments/train_conditional_bonus.py)，出对照图用 [evaluate_diffusion_bonus.py](experiments/evaluate_diffusion_bonus.py)。
- 画质扩展用 [flower_diffusion_quality.py](experiments/flower_diffusion_quality.py) 训练，用 [evaluate_flower_quality.py](experiments/evaluate_flower_quality.py) 评估。每个结果目录的 `metrics.json` 记录了步数、分辨率和初始权重文件。
- 用 [sample_flowers.py](experiments/sample_flowers.py) 自己测试。进入 Lab-NN 目录后运行 `python -m experiments.sample_flowers --list-classes` 列出类别，运行 `python -m experiments.sample_flowers --flower bellflower --count 4` 生成样图。输出默认放在 `experiments/flower_samples/`。
- 试用 16 类权重时，在上述命令后加 `--model-dir experiments/diffusion_quality/unet48_flower16`。可用 `--flower tulip`、`--flower sunflower` 等指定花种，用 `--steps 25`、`50` 或 `100` 比较采样步数。
