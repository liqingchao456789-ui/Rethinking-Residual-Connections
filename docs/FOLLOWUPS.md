# 从功能补偿到特征冗余

[返回首页](../README.md) · [完整复现指南](REPRODUCE.md) · [主实验](METHODS.md) · [文件核验](VERIFICATION.md)

本文把“换一条路是否还能分类”“同一特征能否被别的通道预测”和“这样训练能否提高测试准确率”分开检验。三个问题使用相同的 CIFAR-10 划分与 ResNet-110 第 20 块。为避免比较不同权重造成混淆，凡涉及逐图选择，都固定一个网络，同时缓存它在两种选择下的结果。

## 一　如何复算

在发布目录中安装 `requirements-analysis.txt` 后执行 `python reproduce.py verify` 即可重算主实验和下列全部统计。也可以单独选择一项。

```bash
python followups.py verify --only selection
python followups.py verify --only branch_bn
python followups.py verify --only routing
python followups.py verify --only decorrelation
```

复算依次使用各目录的 `reference/compact/` 与 `reference/tables/`，结果写入 `replayed/followups/`。程序按行核对标签、均值、逐种子数值及已报告的区间。浮点核对的绝对、相对容差均为 1e−7，计数和字符串逐一比较。独立的 `python tests/paper_checks.py` 仅依赖 NumPy，用另一套实现从逐图记录直接核对论文中的关键比较。运行 `python followups.py figures --reference` 可将随包统计重绘为 PNG 和 SVG，保存到 `replayed/supplement_figures/`。同时生成带种子切换功能的离线报告 `replayed/followups.html`。绘图需要完整依赖和中文字体，可用 `R20_FONT` 指定字体路径。

## 二　哪些增益可以归因于分支训练

[对照方案](../branch_bn/PROTOCOL.md)沿用原实验的 A、B 父模型及 H、Z、L、S 掩码。以下四种变体都不训练第 20 块的卷积或 BN 仿射参数。

| 简写 | 后续层训练所见的第 20 块分支 | 评估时分支 BN 用什么统计量 |
|---|---|---|
| D | 保持原有运行统计量 | 父模型 |
| D_BN | 小批次归一化并更新统计量 | 本次更新 |
| D_post | 沿用 D 的后续层 | 临时换成 D_BN 的运行统计量 |
| D_BN_old | 沿用 D_BN 的后续层 | 临时换回父模型的运行统计量 |

J 还更新该分支的卷积和 BN 仿射参数。对任意两种策略 U、V，在四个掩码上分别计算准确率差 Δ = U − V。下列两项的参照掩码不同。

- `off` 为 ΔZ − ΔH。撤掉原组，另一组始终不直通。
- `on` 为 ΔS − ΔL。撤掉原组，另一组始终直通。

对每张图检查 J − D 能否精确分解为 D_BN − D 与 J − D_BN。第一项包含归一化方式改变后下游的再适应，第二项仍包含后续层与可训练分支协同改变的作用。事后交换统计量仅能检验给定权重下的敏感性。

在[干扰敏感度复核](../branch_bn/SENSITIVITY.md)中，D_BN 使用主实验完全相同的供体表。每张接收图各有 9 次同类和异类替换，只改分支入口。将同类减异类的正确次数差除以 9 得到图像级贡献，再计算同样的两项掩码对比。[敏感度表](../branch_bn/reference/tables/test_sensitivity.csv)中的 `old`、`other`、`specific` 分别表示原组、另一组以及原组减另一组。计数采用无符号整数保存，做差前转换为有符号整数。分支更易受干扰不等价于恢复了原特征。

[主表](../branch_bn/reference/tables/test_bn.csv)按比较对象和掩码索引。[逐父模型](../branch_bn/reference/tables/test_by_parent.csv)记录两个方向，[交叉熵](../branch_bn/reference/tables/test_ce.csv)用于补充检查。控制记录中的 B 前缀表示 D_BN，文件名下一位才是父模型的方向。

**可选的逐图检查。** 完成分支归一化实验后，运行 `python tests/full_donor_check.py`。可按需追加 `--device cuda` 或 `--device mps`。[核验程序](../tests/full_donor_check.py)在验证集和测试集分别按每类前 5 张图像取样，让接收图与供体图共同通过整个网络。只在残差分支入口用前向钩子替换对应通道，另一路始终使用接收图本身的输入。程序将 2,400 次正常预测和 86,400 次替换预测与缓存结果逐一比较。只复算公开统计时无需下载权重。

## 三　现有网络能否根据输入选择应保留的组

为兼容各平台的解压工具，提交包内三份方案使用英文文件名。运行完整实验时，程序会在独立工作目录内恢复原始中文文件名，以便核对原始记录中的文件名和摘要值。方案内容保持不变。

1. [初始方案](../selection/PROTOCOL.md)固定六个 JAL、JBL 终点。两种模型分别从 A、B 父模型出发，经 L 条件联合微调恢复全开跳连。在每个模型内部切换保留 A 和保留 B，以训练图上仅一路判对的样本为监督。测试时所有图像都只提供第 20 块当前输入的 192 维统计量。用验证集独立选定预测器和固定保留方向。
2. [共享校准](../selection/CALIBRATION.md)保持权重不变，用相同 8,192 张无标签训练图校准后续 68 个 BN。共享统计量的两条路线可直接组成一个策略。分别校准的两条路线具有不同缓存，单独作为分布诊断。
3. [训练历史与加性参照](../selection/BASELINE.md)增加三个未经历半通道微调的标准模型。另将跳连与分支入口的两种单独干预造成的类别得分变化相加，检验仅靠两个得分损失跨越分类边界能解释多少联合失败。保留原有强干预预测器迁移结果，另报告专门针对 0.75 倍衰减拟合的预测器。

**候选替代事件**的分母是全开时判对的图像。单独抑制跳连或分支入口均保持正确、联合抑制才出错，记为一次事件。以同组事件率减异组事件率，得同组超额。再比较真实选组舍弃的通道和按相同频率随机舍弃通道的超额差，得 `net_enrichment`。事件包含非线性与分布偏移的影响，不直接表示信息量。

| 问题 | 入口 |
|---|---|
| 强制半通道与衰减、候选事件、门值交换 | [test_summary.csv](../selection/reference/tables/test_summary.csv) |
| 共享统计量与分开校准的结果 | [test_calibration.csv](../selection/reference/tables/test_calibration.csv) |
| 基础模型、微调模型、同强度预测器和加性参照 | [test_paired.csv](../selection/reference/tables/test_paired.csv) |
| 模型选择、测试时间、输入与程序摘要 | [development](../selection/reference/development/) |
| 仅从完整推理可重建的交叉熵、间隔和幅度 | [diagnostics](../selection/reference/diagnostics/) |

文件名中的 `test` 可替换为 `validation`。测试表里 `hard_SA` 指抑制 A，因此保留 B。带 `keepA` 的列则指保留 A。注意门控预测器的监督需要训练标签，部署时只使用当前特征。

## 四　从随机初始化训练能否改善泛化

[配对设计](../routing/PROTOCOL.md)在训练前锁定三个种子和第 100 轮终点。每个种子使用相同主干初值、图像次序、增强与学习率。第 20 块通道按前一块的补零位置分层随机等分，不沿用训练结束后依赖激活能量的分组。

- I 采用恒等跳连。F 固定保留 A，G 依据当前输入选择 A 或 B。这里的 F 是训练条件，公式中的 F(x) 仍表示残差分支。
- F 与 G 逐图匹配原跳连的二范数。被屏蔽通道仍会影响尺度，分支也仍读取完整 x。门控比对照多 32 个权重。训练时二值选择用直通估计器传递梯度，推理时用固定运行统计量。
- 独立训练的 F 与强制 G 恒选某组含义不同。前者允许全网为固定掩码适应，后者隔离同一权重内门值与图像的对应关系。若选择 A 的频率为 p，则交换门值后准确率的精确期望为 p × Acc(A) + (1 − p) × Acc(B)。同类内交换先逐类计算，再按样本数加权。该对照只用标签分层计分。
- 泛化差距等于关闭数据增强、使用评估模式的训练准确率减测试准确率。需同时核对测试准确率。只有 G 相对 I、F 的配对测试差值在三个种子上均为正，才称本设置中观察到方向一致的提升。

[训练记录](../routing/reference/compact/training.csv)中的训练正确率来自增强过的在线小批次。判断泛化请使用[固定权重的准确率](../routing/reference/tables/accuracy.csv)和[配对差值](../routing/reference/tables/routes.csv)。[分类别结果](../routing/reference/tables/by_class.csv)给出门值选择比例及同类内交换差异。分类别的真实标签不进入门控网络。

离线报告增加了一个事后推算。固定 G 的两个强制选项，设每个种子下两种选择都判对的图像数为 b，恰好一种选择判对的图像数为 d，其中模型选对的比例为 q。总体正确张数为 b + dq。若恒等模型共判对 h 张图，追平它需要在 d 张中选对 h − b 张。这个数量只说明给定权重下的选择空间，不能用于训练或替代可部署模型。计算可由[分歧样本计数](../routing/reference/tables/reconstruction_counts.csv)的 `test / quadrant / learned` 与[分类统计](../routing/reference/tables/accuracy.csv)复核。各分母先在同一种子内计算。

## 五　直接测量可重建性

[线性重建方案](../routing/RECOVERY.md)只用未经增强的训练图计算通道均值、标准差和岭回归系数。每图四个空间位置，主分析用象限均值，敏感性分析用象限内固定点。分别以保留组和“保留组加残差分支输出”预测另一组。模型间主比较用两个方向等权的 `balanced`，避免把偏好方向混入表征差异。同一 G 内另列 `policy`、`permuted` 和二者之差。

- [总体及分种子重建表](../routing/reference/tables/recovery_summary.csv)给出 R² 和对应的逐图相对误差。R² 以总误差比计算。逐图相对误差先以每张图的目标偏离量归一化，再平均。
- [直接选组方案](../routing/DECISION.md)把可重建性转成一个固定决策。对同一张图估算两种方向的相对误差，舍弃更易重建的一组。用已缓存的 G 两种选择对比该规则、原门控和幅度参照。另在类别与幅度联合分层内交换，检验粗略匹配后的差异。
- [正确率与交换对照](../routing/reference/tables/reconstruction_policy.csv)中主分析取 `quadrant / skip`，`minus_shuffle` 是较同频全局置换的百分点差。[分歧图计数](../routing/reference/tables/reconstruction_counts.csv)给出两方向仅一方判对时的选择情况。规则使用当前块可见的数值，未额外训练一个分类模型。

**可选的独立核验。** 完成九个网络的训练和特征提取后，可运行 `python tests/full_readout_check.py`。[核验程序](../tests/full_readout_check.py)直接对带有正则项的增广矩阵求最小二乘解，分开重算两种空间尺度、两个保留方向、两种预测方式及均值参照的验证集与测试集逐图误差。它还会报告双精度计算与压缩记录之间选组决定不同的次数。只复算公开统计表时无需本步骤。

## 六　训练时主动降低通道相关性

[续训方案](../decorrelation/PROTOCOL.md)以 I 和 G 的第 100 轮权重为起点，各自重置优化器，固定学习率 0.0001，全网再训练 10 轮。每个种子与主干组合分别接受以下三个处理。每个处理均计算四象限均值和通道相关矩阵，梯度中只有选定项参与额外更新。

| 简写 | 训练损失 | 对应通道对 |
|---|---|---|
| C | 分类交叉熵 | 无惩罚 |
| X | 分类交叉熵加跨组平均平方相关 | A 与 B 之间 256 对 |
| W | 分类交叉熵加组内平均平方相关 | A 内与 B 内合计 240 对 |

[模型明细](../decorrelation/reference/tables/conditions.csv)包含各网络的分类、交叉熵和表征指标。[配对对照](../decorrelation/reference/tables/contrasts.csv)按数据划分、主干、比较与指标索引。主要比较为 `test / G / X-minus-C`，另报告恒等主干和组内约束。`cross_r2` 和 `within_r2` 是各通道对的平均平方相关，`overall_r2` 是 496 对通道的平均值。`ridge_r2` 是合并两方向误差后的样本外线性重建决定系数。两类指标的信息不同。`train_minus_split` 仅在测试表中表示无增强训练准确率减测试准确率。

`decorrelation/reference/compact/` 包含逐图正确性、交叉熵以及通道的一阶矩、未中心化二阶矩。训练集矩可用于拟合岭回归。测试集矩可用于计算平方误差。评估程序同时逐图比较预测和真实激活，核对由矩重算的结果。计算相关系数时以每个数据划分自身的统计量居中，计算重建误差时统一用训练集均值与标准差。训练损失的小批次统计量与整份划分的测量值略有区别。

**重新分组诊断。** [追加方案](../decorrelation/REPARTITION.md)记录了分析动机和确定时间。重分组只改变线性预测的输入和目标集合，全网前向预测保持不变。读表时可比较同一行条件下的 `ridge_r2` 与 `resplit_ridge_r2`，也可对照 `cross_r2` 与 `resplit_cross_r2`。每次划分的岭回归系数都仅用训练集统计量拟合。原分组与 512 次分组均值的分歧提示结果对分组的依赖，无法直接判断语义信息转移。三种子始终是三个独立训练起点。

## 七　怎样重跑与恢复

```bash
python reproduce.py all --with-freeze --with-followups --no-plots
python reproduce.py figures
python followups.py figures
```

有官方二进制存档时先用 `python reproduce.py data --archive FILE`。主实验已完成时可改用 `python followups.py all`。只做某一阶段，将最后的 `all` 换成 `selection`、`branch_bn`、`routing` 或 `decorrelation`。从头训练需要 CUDA。四个阶段各自的要求如下。

| 阶段 | 读取 | 新运行写到 |
|---|---|---|
| selection | 基础模型、JAL/JBL、设计文件和原始数据 | selection/work/ |
| branch_bn | 六个父模型、配对设计、D 与 J 终点与其正常预测 | branch_bn/runs/、probes/、records/、tables/ |
| routing | 仅需原始数据与相同的初值和采样规则 | routing/runs/、records/、replayed/compact/、tables/ |
| decorrelation | 上一步的三个 I 和三个 G 终点，缺少时按同一配置训练 | decorrelation/runs/、records/、tables/ |

已保存完整训练结果时，可用 `python followups.py routing --no-train --device mps` 或 `python followups.py branch_bn --no-train --device mps` 做本机评估。去相关对照对应 `python followups.py decorrelation --no-train --device mps`。设备参数也接受 `cuda`、`cpu`、`auto`。可用 `--experiment` 指定同版主实验目录，`--base` 指定包含三个 K3B19 子目录的基础模型根目录，`--archive` 指定数据。外部实验目录需完整。归一化训练如需另放数据，程序会在临时目录中准备副本。

若新主实验没有触发增加种子的规则，原始主实验仍按一个种子报告。后续分析独立要求三个种子，程序会补齐所需的 D、J 训练，将正常预测、供体测量与锁定记录另存。D、J 和 D_BN 三者都会在相同供体下接受测量。基础文件写到 `supplemental_core/`，保留原主实验的测试范围。若从外部导入父模型，冻结模型对照仍需与之匹配的三个基础模型。

**证据边界。** 三个种子先各自汇总，再等权平均。父模型 A、B 两个方向在各自种子内等权。区间取固定权重下按图像类别分层、2,000 次配对重抽的百分位数。它们不反映重新训练的不确定性。官方测试集在前序研究中已多次使用，后续分析是探索性的。随包压缩记录足以复算所列统计量，重新提取激活、拟合读出器与重跑训练需要官方数据和模型。
