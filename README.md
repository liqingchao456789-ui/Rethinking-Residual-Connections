# 重新思考残差连接

**移除直通通道后，残差分支能补偿多少分类功能？按输入选择直通通道，能否提高测试准确率？**

本仓库提供 CIFAR-10 / ResNet-110 的对照实验、逐图统计记录与复现程序。主实验把移除旧通道和新增另一组通道分开，再比较两种训练范围。后续实验依次检验批归一化的影响、给定输入时的通道选择和从头训练的泛化表现，并直接比较数值可重建性与分类贡献。

[复现指南](docs/REPRODUCE.md) · [实验设计与指标](docs/METHODS.md) · [后续实验与图表](docs/FOLLOWUPS.md) · [主实验 14 页图册](reference/figures/atlas.pdf) · [核心结果](reference/tables/paper_results.csv) · [效应分解](reference/tables/paper_contrasts.csv) · [发布核验](docs/VERIFICATION.md)

[![在 Google Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liqingchao456789-ui/Rethinking-Residual-Connections/blob/v1.2.1/notebooks/Colab.ipynb)

## 一键复现论文中的五幅图、两张表

[下载 v1.2.1 提交包](https://github.com/liqingchao456789-ui/Rethinking-Residual-Connections/releases/download/v1.2.1/Rethinking-Residual-Connections-v1.2.1.zip) 并解压，在含 `reproduce.py` 的目录执行下列命令。使用 Python 3.11 或更新版本，推荐独立虚拟环境。首次安装依赖后可以离线运行。

```bash
python -m pip install -r requirements-paper.txt
python reproduce.py paper
```

`paper/` 中会生成五幅组合图（矢量 PDF 和 576 dpi PNG）、两张黑白三线表（PDF 和 CSV）及 `checks.json`。只需 CPU，无需 Word、GPU、模型权重或 CIFAR-10 原始图像。图 1 用于说明原理，图 2 的数据引自文献，图 3–5 和两张表取自随包实验记录。[数据来源、字体和 Word 比对方法](docs/REPRODUCE.md#paper)

v1.2.1 沿用 [v1.1.0 的逐图记录](https://github.com/liqingchao456789-ui/Rethinking-Residual-Connections/releases/tag/v1.1.0) 和 v1.2.0 的五图两表。新版本按文献 [5] 的 arXiv v5 网页版校正了图 2(c) 的表号，并从同一批预测复算正文新增的对照。查看 [复核说明](docs/REPRODUCE.md#diagnostics) 或打开 `paper/checks.json` 中的 `diagnostics`，可找到两种 BN 校准方式的事后上界、各随机种子追平恒等模型的选组门槛和两通道反例。

## 从逐图记录复核论文数字

使用 Python 3.11 或更新版本。在项目根目录中运行以下命令。直接解压提交包的读者可以跳过前两行。

```bash
git clone --depth 1 --branch v1.2.1 https://github.com/liqingchao456789-ui/Rethinking-Residual-Connections.git
cd Rethinking-Residual-Connections
python -m pip install -r requirements-analysis.txt
python reproduce.py verify
```

这一步仅需 CPU。程序读取不含图像的逐图记录，重算验证集 348 项、测试集 312 项估计及 95% 区间，核对分层冻结的 6 种条件，并逐行核验 33 张后续结果表。输出写入 `replayed/`。安装完依赖后可以离线运行。数据文件的统计粒度见[记录说明](docs/METHODS.md#随包记录能核对什么)。

## 从随机初始化开始

在带 CUDA 版 PyTorch 的 A100 40 GB 或 L4 24 GB 环境中运行。程序会获取官方 CIFAR-10 二进制文件并检查 SHA-256。

```bash
python -m pip install -r requirements.txt
python reproduce.py smoke
python reproduce.py all --with-freeze --with-followups --no-plots
python reproduce.py figures
python followups.py figures
```

- `smoke` 用合成小批次检查模型与优化器，不产生论文中的实验结果。
- `all` 从头训练 3 个基础模型，生成 6 个父模型与 Adam 状态，按预先约定决定是否把主实验从 1 个种子扩展到 3 个，并完成干扰、互换和统计分析。
- `--with-freeze` 追加独立的分层冻结实验。
- `--with-followups` 另跑冻结选组、24 条分支归一化对照、9 个从随机初始化训练的网络和 18 条去相关对照。若只做原始主实验，可同时省略这两个开关。
- `--no-plots` 将作图留到最后一步。重绘仓库随附的图表可单独运行 `python reproduce.py figures --reference`，以及 `python followups.py figures --reference`，需要 Matplotlib 和中文字体。

**干净目录下的完整训练不依赖任何外部模型权重。** 已跑过的目录会校验并复用已完成的阶段。分步运行、断点续跑、设备要求和输出位置见[复现指南](docs/REPRODUCE.md)。

## 主实验得到了什么

主实验在第 20 个残差块对 32 通道的输入 $x$ 施加跳连掩码 $M$。除专门屏蔽或替换分支入口的诊断外，分支 $F$ 仍接收完整的 $x$。下式对应未做范数匹配的二值掩码。

$$y=\operatorname{ReLU}\big(M\odot x+F(x)\big)$$

![四种掩码和两种训练范围](reference/figures/design.png)

父模型已适应其中 16 个通道直通。D 只更新第 21 块到分类头，J 同时更新第 20 块残差分支。下表是原始运行的官方测试集结果，对 3 个训练种子和 A、B 两个方向等权平均。差值使用未舍入值计算。

| 条件 | 直通通道 | D 准确率 | J 准确率 | J − D（百分点） |
|---|---|---:|---:|---:|
| H 保持 | 原组 16 个 | 90.482% | 90.592% | +0.110 |
| Z 移除 | 无 | 86.048% | 88.690% | +2.642 |
| L 新增 | 两组共 32 个 | 91.312% | 91.325% | +0.013 |
| S 切换 | 另一组 16 个 | 89.598% | 90.362% | +0.763 |

仅看分类准确率仍然难以判断网络用了哪些输入。我们进一步固定跳连，让分支接收来自同类或异类图像的部分通道。用同类替换减异类替换的准确率之差度量干扰敏感度 $R$，记 $Q=R_J-R_D$。

**移除原组后，联合更新的网络对分支入口的原组干扰更敏感。** 相对保持条件，测试集 $Q_Z-Q_H$ 为 **+14.139 个百分点**，逐图配对 95% 区间为 [13.969, 14.303]。只平均后续两个复验种子时为 +12.832 个百分点。这个量反映干扰敏感度的变化，表中的 +2.642 是 Z 条件的实际分类准确率增益。扣除保持条件下的 +0.110，额外增益为 +2.532 个百分点。

![不同掩码下的效应分解](reference/figures/contrast.png)

验证集上的互换实验也显示分支与后续网络存在配合关系。重新校准后续 BN 后，将 H 分支放入 Z 模型平均损失 7.67 个百分点，反向互换损失 0.23 个百分点。相对仅关闭跳连，Z 条件的分支更新使 ReLU 前的平方误差下降 7.80%。允许每个模型单独使用一个最优整体缩放系数时，平方误差平均缩减 13.73%。这些比例衡量分支改变量与缺失直通项的逐元素偏差，不能换算为恢复的语义信息量。

## 补充实验与证据边界

在独立的[分层冻结实验](reference/tables/freeze/summary.csv)中，切换跳连后，完全不更新、只校准后续 BN、只训练后续层及联合训练的测试准确率依次为 23.383%、73.908%、89.587% 和 90.345%。后续网络本身具有较强的适应能力。该实验与主实验分别训练，结果单独报告。

区间针对固定模型与供体下的样本波动。只有三个训练种子，且种子 23 参与了扩展决策。官方测试集在这个系列的前序实验中也曾使用。结果适用于这里的模型、位置、数据集和训练预算。

## 输入门控与特征冗余

### 分支归一化能否解释原来的增益

补做 24 个对照。仍只训练后续层，但允许第 20 块分支按小批次归一化并更新运行统计量，记为 D_BN。另一组关闭时，移除原组相对保持原组的额外收益可以沿以下顺序分解。

| 比较 | 测试准确率的额外增益（百分点） | 95% 配对区间 | 原组敏感度的额外变化（百分点） |
|---|---:|---:|---:|
| J 减 D | +2.532 | [2.292, 2.772] | +14.139 |
| D_BN 减 D | +0.052 | [−0.017, 0.120] | +0.014 |
| J 减 D_BN | +2.480 | [2.243, 2.710] | +14.125 |

**只改变分支的归一化方式，无法解释大部分额外收益。** 再开放分支参数后，三个种子的额外分类增益依次为 2.270、2.595 和 2.575 个百分点。该项包括卷积、归一化仿射参数与后续层的共同适应。两项差值在算术上相加，不代表两个独立的因果机制。

[准确率分解](branch_bn/reference/tables/test_bn.csv) · [干扰敏感度分解](branch_bn/reference/tables/test_sensitivity.csv) · [归一化对照图](reference/followups/06_branch_bn.png)

### 输入能预测保留哪组通道吗

在恢复全开跳连的 6 个冻结模型中，未重新校准 BN 时，固定与逐图选择的测试准确率分别为 49.30% 和 56.83%，相差 7.54 个百分点。若未选组保留 75% 幅度，按该条件重新拟合和重选固定组时差值为 0.18 个百分点，沿用置零时的规则则为 0.03 个百分点。差值均按未舍入值计算。

两种掩码共用重新校准的后续 BN 统计量时，固定与逐图选择分别达到 74.92% 和 79.18%。借助真实标签对每张图选择正确的预测，两种掩码共用统计量时的上界为 89.85%，分别校准时的上界为 92.95%。全开并单独校准的参照为 91.27%。上界依赖测试标签，实际选组器只能读取当前输入。

如果分别屏蔽跳连与分支入口都能维持正确分类，同时屏蔽才出错，就记录为一次候选替代事件。只考察原先判对的图像，屏蔽同组时的事件发生率为 11.96%，屏蔽不同组时为 7.32%。按输入选择舍弃组时，这两种事件的频率差比等频随机置换低 0.93 个百分点。由此不能将选组收益解释为门控优先删除了可替代的特征。

[干预设计](selection/PROTOCOL.md) · [双路径对照](selection/reference/tables/test_paired.csv) · [校准对照](selection/reference/tables/test_calibration.csv)

### 从头学习门控能否改善泛化

从相同主干初值训练 100 轮，固定样本顺序和增强。按末轮模型、评估模式及无增强图像计算。三个随机种子等权平均。固定和门控各保留 16 个通道，逐图匹配跳连范数。缩放系数使用完整输入和保留部分的二范数之比，计算时两个平方和的下限均为 $10^{-12}$。未直通的通道仍会影响幅度。

| 第 20 块的跳连 | 训练准确率 | 验证准确率 | 测试准确率 | 训练减测试（百分点） |
|---|---:|---:|---:|---:|
| 恒等 | 99.97% | 91.17% | 91.24% | 8.73 |
| 固定半通道 | 99.97% | 91.37% | 91.30% | 8.67 |
| 依据当前输入选组 | 99.95% | 90.68% | 90.78% | 9.18 |

![相对独立训练模型与同一网络不同选组方式的测试准确率差](reference/followups/08_routing.png)

**同一门控网络内，打乱门值使准确率平均下降 0.62 个百分点。在独立训练的模型之间，门控比恒等跳连低 0.46 个百分点。** 前一项检验模型是否利用了输入与选择的对应关系，后一项检验在本次训练预算下采用这种结构的净收益。

[门控示意图](reference/followups/05_gate.png) · [三种子明细](routing/reference/tables/routes.csv) · [按类结果](routing/reference/tables/by_class.csv)

### 易于重建的通道是否适合舍弃

用训练图上的象限均值拟合岭回归，在测试图上以一组通道重建另一组。恒等、固定和输入门控的双向重建 R² 分别为 0.742、0.751、0.873。在同一个门控网络中，平均有 4.76% 的测试图像仅一种选法能判对。对这部分图，原门控平均选对 64.20%，舍弃相对重建误差较小的组时选对 50.15%。各比例均先在种子内计算。对种子 23、41、67，门控比重建规则分别多判对 84、55、63 张，折算为总体准确率平均高 0.67 个百分点。这与打乱同一模型门值得到的 0.62 个百分点使用不同的对照。

[重建质量](routing/reference/tables/recovery_summary.csv) · [选组计数](routing/reference/tables/reconstruction_counts.csv) · [置换对照](routing/reference/tables/reconstruction_policy.csv)

### 训练时主动降低线性重叠

三种续训从同一种子、同一架构的第 100 轮终点出发，重置 Adam，使用相同的 10 轮样本和增强。下表显示门控网络的三种子均值。最后一列先计算每个种子的配对差，再对种子等权平均。

| 续训方式 | 跨组平均 r² | 组内平均 r² | 全部通道对平均 r² | 原分组重建 R² | 重分组重建 R² | 测试准确率 | 相对普通续训（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 普通续训 | 0.121 | 0.096 | 0.109 | 0.874 | 0.834 | 90.59% | 参照 |
| 跨组约束 | 0.016 | 0.213 | 0.111 | 0.468 | 0.744 | 90.42% | −0.17 |
| 组内约束 | 0.056 | 0.015 | 0.036 | 0.737 | 0.602 | 90.56% | −0.02 |

![三个起点下，普通续训、限制跨组相关和限制组内相关后的通道相关矩阵](reference/followups/13_channel_map.png)

图中每行固定一个种子。每个方阵按 A、B 排列通道。深色表示相关系数绝对值较大。中列的两个非对角区域变浅，同一组内的深色区域却更集中。三个种子的跨组平均平方相关均下降，组内平均平方相关均上升。

根据种子 23 的训练日志，在本轮测试前增加了一项[追加分析](decorrelation/REPARTITION.md)。仅将读出通道重新划分 512 次，每次用训练图重新拟合岭回归，保持模型的分类结果不变。跨组约束相对普通续训的重建 R² 降幅从 0.407 缩小到 0.090，组内约束的降幅从 0.137 增至 0.232。模型和分类结果不变，两种约束按重建 R² 降幅的排序却发生逆转。该分析始于首个种子的训练和验证记录已可见时，512 次划分不增加独立训练次数。

门控模型的跨组、组内约束相对普通续训的测试准确率差分别为 −0.17 和 −0.02 个百分点，配对区间分别为 [−0.38, 0.02] 和 [−0.21, 0.15]。恒等模型的相应差值为 +0.01 和 −0.04 个百分点。**在这个数据集、层位和短期续训预算下，降低线性重叠没有带来方向一致的测试准确率提升。** 这些区间未排除小幅收益或损失。

[对照方案](decorrelation/PROTOCOL.md) · [全部差值](decorrelation/reference/tables/contrasts.csv) · [通道相关图](reference/followups/13_channel_map.png)

### 查看可交互的实验报告

安装完整绘图依赖后，在仓库根目录执行 `python followups.py figures --reference`。用浏览器打开 `replayed/followups.html`，可切换三个种子，查看每项的原始表格，并拖动滑块估算门控模型在多少张图上还需要选对才能追平恒等模型。估算固定两种选法的分类结果，使用测试标签，仅供事后解释。

## 仓库导航

| 位置 | 内容 |
|---|---|
| [reproduce.py](reproduce.py) | 统一命令入口和阶段顺序 |
| [warmup/](warmup/) | 原始 100 轮训练器、网络、划分与采样校验 |
| [src/manuscript/](src/manuscript/) · [图表校验基准](reference/paper/checks.json) | 五幅论文组合图、两张三线表及 Word 核对 |
| [src/parents.py](src/parents.py) | 通道配对、独立适应、保存 Adam 一阶和二阶矩 |
| [src/train.py](src/train.py) · [src/steps.py](src/steps.py) | 四组对照、更新范围、冻结与状态恢复 |
| [src/probe.py](src/probe.py) · [src/swap.py](src/swap.py) | 配对干扰、分支互换和 BN 校准 |
| [src/freezing.py](src/freezing.py) | 独立的六种分层冻结条件 |
| [src/analyze.py](src/analyze.py) · [src/figures.py](src/figures.py) | 配对统计、置信区间和图册 |
| [followups.py](followups.py) | 四项后续研究的复算、重训与重绘入口 |
| [selection/](selection/) · [branch_bn/](branch_bn/) · [routing/](routing/) · [decorrelation/](decorrelation/) | 冻结模型、分支归一化、配对训练与去相关对照的程序、方案及记录 |
| [tests/paper_checks.py](tests/paper_checks.py) | 独立复核关键数值、分母及选择方向 |
| [reference/](reference/) | 原始运行的汇总表、逐图统计、环境和文件指纹 |
| [tests/](tests/) | 合成小批次测试与真实父模型检查 |
| [notebooks/Colab.ipynb](notebooks/Colab.ipynb) | 按阶段执行并导出结果 |
