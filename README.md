# 重新思考残差连接

**关掉一组跳连以后，残差分支能补回多少作用？**

本仓库提供 CIFAR-10 / ResNet-110 的对照实验、逐图统计记录与复现程序。主实验把移除旧通道和新增另一组通道分开，再比较两种训练范围。补充实验单独考察残差分支、后续网络和批归一化统计量各自能恢复多少分类能力。

[复现指南](docs/REPRODUCE.md) · [实验设计与指标](docs/METHODS.md) · [14 页图册](reference/figures/atlas.pdf) · [核心结果](reference/tables/paper_results.csv) · [效应分解](reference/tables/paper_contrasts.csv) · [发布核验](docs/VERIFICATION.md)

[![在 Google Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liqingchao456789-ui/Rethinking-Residual-Connections/blob/v1.0.0/notebooks/Colab.ipynb)

## 先复核论文数字

使用 Python 3.11 或更新版本。在项目根目录中运行以下命令。直接解压提交包的读者可以跳过前两行。

```bash
git clone --depth 1 --branch v1.0.0 https://github.com/liqingchao456789-ui/Rethinking-Residual-Connections.git
cd Rethinking-Residual-Connections
python -m pip install -r requirements-analysis.txt
python reproduce.py verify
```

这一步仅需 CPU。程序读取不含图像的逐图记录，重算验证集 348 项、测试集 312 项估计及 95% 区间，并核对补充实验的 6 种条件。输出写入 `replayed/`。安装完依赖后可以离线运行。数据文件的统计粒度见[记录说明](docs/METHODS.md#随包记录能核对什么)。

## 从随机初始化开始

在带 CUDA 版 PyTorch 的 A100 40 GB 或 L4 24 GB 环境中运行。程序会获取官方 CIFAR-10 二进制文件并检查 SHA-256。

```bash
python -m pip install -r requirements.txt
python reproduce.py smoke
python reproduce.py all --with-freeze --no-plots
python reproduce.py figures
```

- `smoke` 用合成小批次检查模型与优化器，不产生论文中的实验结果。
- `all` 从头训练 3 个基础模型，生成 6 个父模型与 Adam 状态，按预先约定决定是否把主实验从 1 个种子扩展到 3 个，并完成干扰、互换和统计分析。
- `--with-freeze` 追加独立的分层冻结实验。只复现四组对照时可省略。
- `--no-plots` 将作图留到最后一步。重绘仓库随附的图表可单独运行 `python reproduce.py figures --reference`，需要 Matplotlib 和中文字体。

**干净目录下的完整训练不依赖任何外部模型权重。** 已跑过的目录会校验并复用已完成的阶段。分步运行、断点续跑、设备要求和输出位置见[复现指南](docs/REPRODUCE.md)。

## 主实验得到了什么

第 20 个残差块的输入为 32 通道的 $x$。分支 $F$ 始终接收完整的 $x$，只有跳连上的二值掩码 $M$ 发生变化。

$$y=\operatorname{ReLU}\big(M\odot x+F(x)\big)$$

![四种掩码和两种训练范围](reference/figures/design.png)

父模型已适应其中 16 个通道直通。D 只更新第 21 块到分类头，J 同时更新第 20 块残差分支。下表是原始运行的官方测试集结果，对 3 个训练种子和 A、B 两个方向等权平均。差值使用未舍入值计算。

| 条件 | 直通通道 | D 准确率 | J 准确率 | J − D（百分点） |
|---|---|---:|---:|---:|
| H 保持 | 原组 16 个 | 90.482% | 90.592% | +0.110 |
| Z 移除 | 无 | 86.048% | 88.690% | +2.642 |
| L 新增 | 两组共 32 个 | 91.312% | 91.325% | +0.013 |
| S 切换 | 另一组 16 个 | 89.598% | 90.362% | +0.763 |

仅看分类准确率仍然难以判断网络用了哪些输入。我们进一步固定跳连，让分支接收来自同类或异类图像的部分通道。用两种干扰下的准确率之差度量分支敏感度 $R$，记 $Q=R_J-R_D$。

**移除原组后，联合更新使分支进一步依赖原组输入。** 相对保持条件，测试集 $Q_Z-Q_H$ 为 **+14.139 个百分点**，逐图配对 95% 区间为 [13.969, 14.303]。只平均后续两个复验种子时为 +12.832 个百分点。这个量反映干扰敏感度的变化，表中的 +2.642 才是 Z 条件的实际分类准确率增益。

![不同掩码下的效应分解](reference/figures/contrast.png)

验证集上的互换实验也显示分支与后续网络存在配合关系。重新校准后续 BN 后，将 H 分支放入 Z 模型平均损失 7.67 个百分点，反向互换损失 0.23 个百分点。Z 条件在 ReLU 前的逐元素恢复指标仅为 7.80%。这些结果支持本设置下的**部分功能补偿**，尚不足以推断原特征或语义已完整重建。

## 补充实验与证据边界

在独立的[分层冻结实验](reference/tables/freeze/summary.csv)中，切换跳连后，完全不更新、只校准后续 BN、只训练后续层及联合训练的测试准确率依次为 23.383%、73.908%、89.587% 和 90.345%。后续网络本身具有较强的适应能力。该实验与主实验分别训练，结果单独报告。

区间针对固定模型与供体下的样本波动。只有三个训练种子，且种子 23 参与了扩展决策。官方测试集在这个系列的前序实验中也曾使用。结果适用于这里的模型、位置、数据集和训练预算。

## 仓库导航

| 位置 | 内容 |
|---|---|
| [reproduce.py](reproduce.py) | 统一命令入口和阶段顺序 |
| [warmup/](warmup/) | 原始 100 轮训练器、网络、划分与采样校验 |
| [src/parents.py](src/parents.py) | 通道配对、独立适应、保存 Adam 一阶和二阶矩 |
| [src/train.py](src/train.py) · [src/steps.py](src/steps.py) | 四组对照、更新范围、冻结与状态恢复 |
| [src/probe.py](src/probe.py) · [src/swap.py](src/swap.py) | 配对干扰、分支互换和 BN 校准 |
| [src/freezing.py](src/freezing.py) | 独立的六种分层冻结条件 |
| [src/analyze.py](src/analyze.py) · [src/figures.py](src/figures.py) | 配对统计、置信区间和图册 |
| [reference/](reference/) | 原始运行的汇总表、逐图统计、环境和文件指纹 |
| [tests/](tests/) | 合成小批次测试与真实父模型检查 |
| [notebooks/Colab.ipynb](notebooks/Colab.ipynb) | 按阶段执行并导出结果 |
