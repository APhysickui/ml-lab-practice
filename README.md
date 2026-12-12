# ML Lab Practice

一份从经典机器学习走到花卉图像生成的实践记录。前六个实验用 NumPy 实现回归、分类和核方法，第七个实验用 PyTorch 比较自编码器、扩散模型与预训练模型微调。Notebook 保留了运行结果，神经网络部分附有训练日志、权重和生成样图。

| 实验 | 入口 |
| --- | --- |
| 线性回归 | [Notebook](Lab-Linear/Lab_Linear.ipynb) |
| 逻辑回归 | [Notebook](Lab-Logistic/Lab_Logistic.ipynb) |
| K 近邻 | [Notebook](Lab-KNN/Lab_KNN.ipynb) |
| 决策树 | [Notebook](Lab-Tree/Lab_Tree.ipynb) · [决策树图](Lab-Tree/decision_tree.png) |
| AdaBoost | [Notebook](Lab-Adaboost/Lab_Adaboost.ipynb) |
| 支持向量机 | [Notebook](Lab-SVM/Lab_SVM.ipynb) |
| 自编码器与扩散模型 | [代码、权重和日志索引](Lab-NN/FILE_INDEX.md) · [扩散实验报告](Lab-NN/diffusion_report.md) |

## 花卉生成

扩散实验从三类 24×24 条件 DDPM 扩展到 16 类 48×48 条件 U-Net，再用 LoRA 微调 Tiny-SD 生成 512×512 花卉照片。三类实验的固定种子测试中，DDIM 从 300 步改为 25 步，本机 CPU 采样时间中位数由 0.792 秒降至 0.048 秒。512×512 实验复用了同样的类别、提示和随机种子比较基座与微调模型，逐类指标见[扩散实验报告](Lab-NN/diffusion_report.md)。

![48×48 条件扩散、Tiny-SD 基座与 LoRA 微调对照](Lab-NN/experiments/diffusion_quality/tinysd_flower16/comparison.jpg)

## 运行实验

使用 Python 3.10 或 3.11。在仓库根目录执行以下命令，然后打开对应子目录中的 Notebook。决策树绘图还需要系统安装 Graphviz，并让 `dot` 在 PATH 中可用。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

六个经典机器学习实验各有评分脚本。进入相应子目录即可运行，例如 `cd Lab-SVM && python autograder.py --json`。

安装 PyTorch 和 torchvision 后，可以直接用仓库中的 16 类权重采样。下列命令生成两张郁金香图，写入 Git 忽略的 `outputs/` 目录。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0
cd Lab-NN
python -m experiments.sample_flowers \
  --model-dir experiments/diffusion_quality/unet48_flower16 \
  --flower tulip --count 2 --seed 7 --steps 25 \
  --output ../outputs/flower-samples
```

重新训练基础模型时，将课程的三类花卉数据放在 `Lab-NN/flowers/<花种>/`。Flower16 的来源、划分和训练命令见[扩散实验报告](Lab-NN/diffusion_report.md#扩展到-16-类-flower16)。512×512 实验还需要报告中指定版本的 Tiny-SD 基座，其下载和 LoRA 推理命令见同一份报告。

课程题目、模板和评分器来自 [MuLabPKU 机器学习课程](https://github.com/MuLabPKU/MachineLearningCourse2025)。原课程说明见 [COURSE.md](COURSE.md) 和 [NN Lab 说明](Lab-NN/README.md)。
