# 复现指南

[返回首页](../README.md) · [实验设计](METHODS.md) · [后续实验](FOLLOWUPS.md) · [Colab 笔记本](../notebooks/Colab.ipynb)

## 选一条路径

| 想要核对的内容 | 命令 | 需要什么 |
|---|---|---|
| 文件完整性 | `python reproduce.py check` | Python 3.11+ 标准库 |
| [论文五图两表](#paper) | `python reproduce.py paper` | CPU、`requirements-paper.txt`，仓库含备用中文字体 |
| 论文中的主要数值 | `python reproduce.py verify` | CPU、NumPy、SciPy |
| 模型前向、反向与冻结策略 | `python reproduce.py smoke` | CPU、PyTorch、NumPy 和 SciPy |
| 用随包表格重绘 14 张图 | `python reproduce.py figures --reference` | Matplotlib、SciPy、NumPy、中文字体 |
| 重绘后续实验的 13 张图 | `python followups.py figures --reference` | Matplotlib、SciPy、NumPy、中文字体 |
| 从零复现四组对照 | `python reproduce.py all --no-plots` | CUDA 环境、官方 CIFAR-10 二进制包 |
| 从零复现主实验与分层冻结 | `python reproduce.py all --with-freeze --no-plots` | 同上，另需补充实验的训练时间和存储空间 |
| 从零复现全部论文实验 | `python reproduce.py all --with-freeze --with-followups --no-plots` | 同上，另需 24 条微调路径、9 次全网训练、18 条去相关对照和后续推理 |

提交 ZIP 和 GitHub 标签 `v1.2.1` 使用同一份源文件。请先解压，再进入含 `reproduce.py` 的目录。以下示例使用 `python`，在 macOS 或 Linux 上可按安装方式换成 `python3`。不要加 `-O`，实验用断言核对数据、冻结参数、顺序和模型状态。

<a id="paper"></a>
## 论文版图表

### 安装和运行

从提交 ZIP 解压，或切换到 Git 标签 `v1.2.1`。进入含 `reproduce.py` 的目录，使用 Python 3.11 或更新版本。以下命令适用于 macOS 和 Linux。Windows PowerShell 可将第二行替换为 `.\.venv\Scripts\Activate.ps1`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper.txt
python reproduce.py paper
```

首次安装后，只需最后一条命令。程序完全在本地使用 CPU，按发布清单核对用到的输入文件，无需下载图像、模型或字体。默认从随包的参考记录重建论文版图表，即使当前目录已有重训结果也不会混用。若要从自己的重训结果绘制实验图册，请使用下文的 `figures` 和 `followups.py figures`。

| 输出文件 | 内容 |
|---|---|
| `paper/Figure_1.pdf` 至 `Figure_5.pdf` | 五幅单页矢量组合图 |
| `paper/Figure_1.png` 至 `Figure_5.png` | 对应的 576 dpi 位图，宽 3,696 像素 |
| `paper/Table_1.csv` 和 `Table_2.csv` | UTF-8 BOM，保留论文的表头、正负号和两位小数 |
| `paper/Table_1.pdf` 和 `Table_2.pdf` | 便于打印的黑白三线表，附表题、单位和表注 |
| `paper/checks.json` | 本次读取的文件和摘要、所用字体、五幅图和两张表的逐项检查结果，以及正文中的[补充计算](#diagnostics) |

可用 `--out 路径` 另选目录。重复执行会替换该目录下的同名输出。计算和比对全部完成后才写入这些文件。正文里的图注仍保留在 Word 中，图文件对应嵌入的图像本身。

### 每一项的来源

| 项目 | 输入及计算 |
|---|---|
| 图 1 | 绘制恒等与关闭跳连两种结构，并用 1 − 0.8 = 0.2 说明分支修正。无训练数据。 |
| 图 2 | 文献 [5] 的 arXiv v5 网页版中，(b) 的 ImageNet-1K 准确率变化量取自[表 1](https://arxiv.org/html/2404.10947v5#S4.T1)，(c) 的 ImageNet-100 长连接消融取自[表 4(a)](https://arxiv.org/html/2404.10947v5#S4.T4)。[mae.csv](../reference/paper/mae.csv) 保存两组数值和表号。这里没有重训 MAE。 |
| 图 3 | (a) 四组掩码。(b) [独立分层冻结对照](../reference/tables/freeze/summary.csv)。(c)、(d) 从[准确率](../branch_bn/reference/tables/test_bn.csv)及[敏感度](../branch_bn/reference/tables/test_sensitivity.csv)读取三个种子的配对效应。(e) 分支[互换](../reference/tables/splice/branch_swap.csv)后，按方向和校准步数分别求验证集损失均值。 |
| 图 4 | (a) 输入门控结构。(b) [固定权重下的选组与校准](../selection/reference/tables/test_calibration.csv)。(c) [模型间与模型内的对照](../routing/reference/tables/routes.csv)。误差棒取各自记录的图像级 95% 区间。 |
| 图 5 | 从[测试集一阶、二阶矩](../decorrelation/reference/compact/test.npz)恢复九张相关矩阵，分别检查 256 对跨组、240 对组内和全部 496 对通道的统计量。其余面板读取[去相关与重新分组结果](../decorrelation/reference/tables/contrasts.csv)。 |
| 表 1 | 从[测试终点](../reference/tables/test/endpoints.csv)选取 3 个种子 × 2 个方向 × 4 种掩码 × 2 种训练范围的 48 个模型。种子内先平均 A、B 两个方向，再跨种子等权平均，增益和增量按 J 减 D 计算。 |
| 表 2 | 从[分类记录](../routing/reference/tables/accuracy.csv)选取 3 种跳连 × 3 个种子 × 3 个划分的 27 行，泛化差距为训练准确率减测试准确率。 |

两张表均在求差后保留两位小数。例如，表 1 新增条件的两项准确率分别显示为 91.31% 和 91.33%，用未舍入数值计算的增益为 0.01 个百分点。图 3(b) 的 89.59% 与表 1 切换条件的 89.60% 来自两次独立实验。

### 对照论文或使用其他字体

```bash
python reproduce.py paper --docx "/path/to/submitted.docx"
python reproduce.py paper --portable --out paper-portable
```

两条命令均为可选操作，第一条需把示例路径替换为本地提交版 Word 的实际路径。程序只读解析文档包内的图片关系和表格，逐幅比较尺寸与 RGB 像素，并检查表头、行名及数值。封面评分表不计入。像素或单元格不一致时返回非零退出码。压缩格式的字节差异单独记录。PDF 三线表的内容与原表对应，字体和版面由脚本排版。仓库不包含个人 Word 文档。

程序优先使用提交时的 macOS 字体（华文黑体、Arial 和 Times New Roman）。缺少这些字体时自动使用[随包中文字体子集](../reference/paper/fonts/README.md)和 ReportLab 的 Vera。第二条命令可在任意平台显式测试该模式。

普通运行按[基准摘要](../reference/paper/checks.json)比对画布尺寸、263 个文字片段、非文字绘图指令及两张表的 55 个单元格。非文字指令包括点、线、误差棒和热力图着色。字形随环境变化时，`reference_rgb_match` 可为 `false`，仍可复核图表内容。严格的 `--docx` 检查要求实际像素相同，建议在原字体环境运行。若只需从逐图统计记录复算指标与区间，请执行下一节的 `verify`。

<a id="diagnostics"></a>
### 复核正文中的对照与事后计算

`python reproduce.py paper` 运行[补充计算](../src/manuscript/diagnostics.py)，把未舍入值写入 `paper/checks.json` 的 `diagnostics` 字段。`python reproduce.py verify` 在完整数值复核结束时调用同一模块并输出摘要。两项命令均只读取随包记录。百分率和百分点分别用 `_pct` 和 `_pp` 标识，差值在舍入前计算。

| 字段 | 核对方法 |
|---|---|
| `validation` | 从[验证集几何量](../reference/tables/validation/geometry.csv)筛出六个 Z 模型。逐模型求相对平方误差的缩减率，再取均值。允许单一整体缩放时，逐模型先将余弦平方，再取均值。两项结果为 7.80% 和 13.73%。 |
| `frozen_selection` | 对照[沿用置零规则](../selection/reference/tables/test_summary.csv)、[重新拟合](../selection/reference/tables/test_paired.csv)和[后续 BN 校准](../selection/reference/tables/test_calibration.csv)。每个种子的两个父模型等权。事后上界统计强制选 A 或 B 至少一种正确的图像，分别计算共用 BN 和分掩码 BN。 |
| `routing` | [从头训练的门控模型](../routing/reference/compact/test.npz)对同一张测试图有两种强制选组结果。逐图复算原门控、象限均值重建规则和等频置换期望，再与[选组统计](../routing/reference/tables/reconstruction_policy.csv)核对。仅在两种选法中恰有一种正确时，选组才会改变分类正误。 |
| `two_channel_example` | 枚举 $a\in\{1,3\}$、$c\in\{-1,1\}$ 的四种等概率组合，令 $b=a+0.1c$。关闭第二通道的跳连后，固定分支为 $(0,-a)$ 时第二输出为零。令分支改为 $(0,b-a)$ 可恢复原输出。若固定原分支并作范数匹配，第一输出变为 $\sqrt{a^2+b^2}$，本例中四种取值互异。这一构造不涉及训练。 |

#### 固定两套候选预测后，选组还差多少

在每个种子的 10,000 张测试图中，记两组选法均正确的张数为 $B$，恰有一组正确的张数为 $D$，配对恒等模型判对的张数为 $I$。固定两套候选预测，要追平恒等模型，须在 $D$ 张图中选对 $I-B$ 张。该门槛由测试标签事后计算，不能据此推断输入一定包含足够的选择线索。

| 种子 | 恰有一组正确 | 门控选对 | 追平所需 | 实际条件选对率 | 所需条件选对率 | 尚差张数 |
|---|---:|---:|---:|---:|---:|---:|
| 23 | 519 | 343 | 387 | 66.09% | 74.57% | 44 |
| 41 | 429 | 275 | 305 | 64.10% | 71.10% | 30 |
| 67 | 479 | 299 | 364 | 62.42% | 75.99% | 65 |

`routing.by_seed` 记录原始计数。重建规则、原门控的条件选对率分别为 50.15%、64.20%，先按种子求比例再等权平均。门控相对重建规则的全测试集增益为 $(84+55+63)/(3\times10000)\times100$，约 0.67 个百分点。门控相对等频置换期望的增益为 0.62 个百分点，相对独立训练的恒等模型则低 0.46 个百分点。

还可以按两种选法的正误是否相同分解门控与恒等模型的差距。以全部测试图为分母，恰有一组正确的图像贡献 −0.257 个百分点，两组同对或同错的图像贡献 −0.207 个百分点。合计为 −0.463 个百分点，各项独立舍入。这一分解只描述既有预测。对两组正误相同的图像，切换门值无法改变正误，但不能由此判断训练为何产生差距。

## 1　只用 CPU 复算

建议在新环境中安装依赖。以下命令适用于 macOS 或 Linux。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python reproduce.py check
python reproduce.py verify
```

预期出现分层冻结核对通过、验证集 348 项和测试集 312 项核对通过。主实验的测试集摘要应约为 `Q(Z) - Q(H) = +14.139 [+13.969, +14.303] pp`。另将执行冻结选组、分支 BN、端到端选组与去相关续训的 CPU 复算。主实验数值比较的绝对容差为 `1e-8`。代码会先检查发布文件的 SHA-256，再对每项统计量及其上下界进行交叉核验。若自行修改了代码，可在另一份干净副本中核验，或用 `python src/records.py` 单独运行统计程序。

重画实验图册或检查训练路径时再安装训练与分析依赖。

```bash
python -m pip install -r requirements.txt
python reproduce.py smoke
python reproduce.py figures --reference
python followups.py figures --reference
```

`replayed/` 中会生成重算的区间、逐组与效应表、分层冻结汇总、PNG、PDF 和合并图册。原始记录保留在 `reference/`。重绘使用已汇总的完整表格，避免把缺少逐图信息的互换或几何量混入数值重算。

## 2　从零训练

推荐打开 [Colab 笔记本](https://colab.research.google.com/github/liqingchao456789-ui/Rethinking-Residual-Connections/blob/v1.2.1/notebooks/Colab.ipynb)。默认先绘制论文图表并进行核验。只看论文图表时，执行前两个代码单元即可。完整训练需选择合适的 GPU，勾选 `TRAIN`，需要分层冻结时再勾选 `FREEZING`。勾选 `FOLLOWUPS` 追加冻结选组、分支 BN、端到端训练和去相关续训。三个开关均选中即可重训全文实验。仅核对原始统计量时无需申请 GPU。

命令行也可独立运行。请保留与 CUDA 配套的 PyTorch，先确认设备。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
python reproduce.py all --with-freeze --with-followups --no-plots
python reproduce.py figures
python followups.py figures
```

训练脚本继承了原实验的设备检查，接受 A100 40 GB 或 L4 24 GB。两者上的训练轨迹可能不同。主实验只用一个训练种子时会得到 16 个终点，触发扩展后为 48 个。原始三种子路线需要 3 × 100 轮全网训练、6 × 10 轮掩码适应，以及 48 × 10 轮分叉训练。另有干扰推理、BN 校准和独立复核。分层冻结会额外训练 36 条各 10 轮的路径。本版另有 24 × 10 轮分支归一化对照、9 × 100 轮配对训练及 18 × 10 轮去相关对照。需为权重、训练记录和中间特征预留存储空间，建议至少 8 GB。

### 数据来源和手动导入

默认从[多伦多大学 CIFAR-10 数据页](https://www.cs.toronto.edu/~kriz/cifar.html)对应的[官方二进制存档](https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz)获取数据。使用 `cifar-10-binary.tar.gz` 的压缩原件，大小 170,052,171 字节，SHA-256 为

```text
c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd
```

默认优先分段获取，失败时另尝试一次官方整包下载。如遇网络限速、代理干扰，或已保存该文件，可将其放入项目根目录，或执行以下命令。使用真实文件路径替换示例路径。

```bash
python reproduce.py data --archive "/path/to/cifar-10-binary.tar.gz"
```

命令会核对摘要并复制到项目根目录。如果根目录已有同名但摘要不符的文件，请先检查并将其移开，以免覆盖。仓库与课程 ZIP 不分发 CIFAR-10 原图或训练权重。

### 分阶段执行

以下命令与整套运行共用同一批训练程序。若之前已经执行 `all`，无需再次从第一步开始。

```bash
python reproduce.py prepare
python reproduce.py pilot
python reproduce.py expand
python reproduce.py test
python reproduce.py swap --device auto
python reproduce.py audit
python reproduce.py analyze
python reproduce.py freeze
python followups.py all
python reproduce.py figures
python followups.py figures
```

| 阶段 | 产物和检查 |
|---|---|
| `prepare` | `base/` 下的三个基础模型、`inputs/` 的六个父模型、掩码、配对索引与摘要，适应曲线在 `parent_logs/` |
| `pilot` | 种子 23 的 16 个终点及 `results/23/validation/decision.json` |
| `expand` | 根据验证集规则加入 41 和 67，或保留 23。三个种子的基础模型与父模型沿用事先构建的输入集 |
| `test` | 将模型和验证决策摘要固定到 `frozen.json`，随后读取测试图像 |
| `swap` | 验证集分支互换，含 0 和 352 批下游 BN 校准数据，写在各自的 `splice/` 中 |
| `audit` | 用 CPU 检查训练轨迹、各阶段权重、冻结区、配对和抽样预测，输出 `tables/种子号/` |
| `analyze` | 基于新运行的逐图输出生成 `tables/核心结果.csv` 和 `tables/核心对比.csv`。若互换已完成，将同时生成其统计表 |
| `freeze` | 另起六种训练或校准条件，单独输出 `freeze/summary.csv`、`freeze/by_seed.csv` 和预测正确性记录 |
| `figures` | 从本次运行的表格绘制 `figures/` 和根目录下的 `跳连四组对照图册.pdf`。需要先完成互换及分析 |

`swap` 支持 `cuda`、`mps` 与 `cpu`。自动模式依次选择 CUDA、MPS 或 CPU。追溯原始设备分工时，可以将训练产物转移到 Mac 再运行 `swap --device mps`。在完整运行中，`--device` 控制互换与后续实验的评估设备，训练仍使用 CUDA。原始 100 轮基础训练使用 A100。历史父模型中，种子 23 来自 A100，种子 41、67 来自 L4。主实验分叉训练与大批量干扰使用 A100，分层冻结分叉训练使用 L4。统一脚本也允许在同一受支持的设备上走完全部阶段。

随包文件使用英文名以便跨平台解压。[paper_results.csv](../reference/tables/paper_results.csv) 对应新运行的 `核心结果.csv`，[paper_contrasts.csv](../reference/tables/paper_contrasts.csv) 对应 `核心对比.csv`。各表保留中文表头，CSV 使用带 BOM 的 UTF-8 编码。

完整运行中各个后续阶段的单独命令、验证锁定与产物目录见[后续复现指南](FOLLOWUPS.md)。

## 3　续跑和自检

- `python reproduce.py prepare --seeds 23` 可先训练指定基础模型和两个父模型，之后执行 `prepare --seeds 41 67` 补齐。三组完成后才会生成完整的 `inputs/checks.json`。其余阶段使用这份固定清单。
- 100 轮训练会保存 `restart*.pt`。掩码适应以单个父模型为完成单位。主实验按已校验的模型和推理条件续跑。中断后保持环境与源代码一致，重跑相应命令即可。若需要重新生成全部权重，请使用新解压的目录。
- 已有可信的完整 `inputs/` 时，可以在干净副本里执行 `python reproduce.py reuse "/path/to/inputs"`，再执行 `python reproduce.py all --no-plots`。该选项用于延续既有运行，首次完整训练无需提供任何检查点。用此方式跳过基础训练时，后续的冻结选组实验还需另行提供匹配的三个基础模型。
- `python tests/check_parents.py` 从真实基础模型和训练图像重新配对，核验六个父模型及 24 组零步验证表现。需要 `base/`、`inputs/` 和官方数据包。CPU 重算的容差与训练起点检查一致。
- 三种子原始推理文件齐备后，可用 `python src/records.py --export results --output records` 导出这次运行的紧凑记录。新运行的统计应与论文比较，不会自动覆盖 `reference/`。

Colab 运行时会回收临时文件。笔记本最后一格的 `summary` 下载表格和图册，`resume` 额外保存模型、日志、预测及中间状态。恢复前解压到同版项目根目录，并再次提供官方数据包。训练负载较大时建议按阶段保存。

## 4　环境与字体

| 环节 | 原运行记录 |
|---|---|
| 主实验训练与干扰 | Python 3.13.18，PyTorch 2.14.1+cu130，CUDA 13.0，cuDNN 92400，NumPy 2.4.6，A100-SXM4-40GB |
| 本地模型核验与互换 | macOS，Python 3.13，PyTorch 2.16.0，NumPy 2.5.5，CPU 和 MPS |
| 统计与作图 | Python 3.13.13，NumPy 2.5.5，SciPy 1.18.1，Matplotlib 3.11.2 |

依赖清单给出安装范围。表中记录了原始环境，未逐一验证范围内的每种组合。固定了数据划分、顺序、增强和随机种子，GPU 型号、软件版本及浮点归约仍可能改变最终权重、通道配对或验证集决策。原始数值复核请使用 `verify`。

绘图时若没有找到中文字体，可以设置 `Q20_FONT` 指向支持中文的字体文件，再运行 `figures`。Linux 示例为 `export Q20_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc`。后续实验可用同一字体，执行 `export R20_FONT="$Q20_FONT"`。也可以直接阅读已嵌入字形的[参考图册](../reference/figures/atlas.pdf)。
