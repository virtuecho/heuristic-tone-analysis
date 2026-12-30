# heuristic-tone-analysis

[English](./README.md) | 简体中文

## 项目介绍

heuristic-tone-analysis 是一个离线英文语气分类器。输入一条英文回复，它会判断语气更接近 `friendly`（友善）、`neutral`（中性）还是 `hostile`（敌意）。它只分析这条回复，不读取上下文。

这个项目探索在 **1,024 字节**的程序大小限制下，分类器能多准确地判断语气。当前的 [`src/tone.py`](src/tone.py) 用 **693 个 UTF-8 字节**容纳了 321 个训练得到的权重、解码代码、评分公式和命令行入口。这个大小不含 Python 解释器、训练工具、数据和检查点。

仓库已经包含训练好的模型，可以直接预测。你也可以在本地训练，搜索更好的权重和评分公式。训练结果保存在检查点中，不会自动改写 `src/tone.py`。

**使用限制**　模型把 “Great job.” 判为友善，却把 “Thank you!” 判为敌意。它适合做小型分类器实验，请勿用它自动处罚用户。

## 快速开始

在仓库根目录打开终端，选择对应系统。**只想预测，完成第 1 步即可。** 首次训练从第 2 步开始，已配置好环境可直接跳到第 3 步。

- **只做预测**需要 Python 3.9+ 和标准库。离线使用时可单独复制 `src/tone.py`。
- **本地训练**需要 Python 3.12 或更高版本、venv 和 curl。建议使用 64 位 Python 3.13。Git 忽略 `.tone/`，首次克隆后请先运行 `--setup`。它会创建 `.tone/env`、安装[训练依赖](research/requirements.txt)，并下载三份 IAC 数据到 `.tone/data`，校验后退出。只有准备阶段需要联网。

### Windows（PowerShell）

#### 1. 预测一条英文回复

示例的预期输出为 `friendly`。

以下两种方式任选一种。找不到 `py`，或 `python`、`python3` 指向 Microsoft Store 占位程序时，可以直接使用 Codex 自带的解释器，无需修改 `PATH`。

**使用 Codex 自带的 Python**

不同版本的 Codex 可能使用不同的解释器路径。已用 Python 3.12.16 验证预测和进度查询，尚未验证完整训练流程。

```powershell
& "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" src\tone.py "Great job."
```

**使用 Windows Python 启动器（`py`）**

```powershell
py -3 src\tone.py "Great job."
```

#### 2. 首次配置训练环境

根据可用的 Python 解释器选择一条命令即可。

**Codex**

```powershell
& "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" src\tone.py --train --setup
```

**Windows Python Launcher (`py`)**

```powershell
py -3.13 src\tone.py --train --setup
```

#### 3. 启动或继续训练

看到 `Local setup complete` 后，运行以下命令。默认会持续训练。

```powershell
.\.tone\env\Scripts\python.exe src\tone.py --train
```

#### 4. 查看进度和停止训练

另开终端，在仓库根目录查看进度。要停止训练，在原终端按 `Ctrl+C`。下次运行第 3 步的命令即可续训。

```powershell
.\.tone\env\Scripts\python.exe src\tone.py --train --status
```

### macOS / Linux

#### 1. 预测一条英文回复

示例的预期输出为 `friendly`。

```sh
python3 src/tone.py "Great job."
```

#### 2. 首次配置训练环境

```sh
python3.13 src/tone.py --train --setup
```

#### 3. 启动或继续训练

看到 `Local setup complete` 后，运行以下命令。默认会持续训练。

```sh
python3 src/tone.py --train
```

#### 4. 查看进度和停止训练

另开终端，在仓库根目录查看进度。要停止训练，在原终端按 `Ctrl+C`。下次运行第 3 步的命令即可续训。

```sh
python3 src/tone.py --train --status
```

## 在 Python 中调用（所有系统）

```python
from src.tone import predict

predict("Great job.")              # friendly
predict("Can we meet tomorrow?")  # neutral
predict("You are an idiot!")      # hostile
```

## 训练选项（所有系统）

默认持续训练，直到按 Ctrl+C 停止。请保持终端开启并避免电脑休眠。若提示 `Setup required`，重新运行对应系统的配置命令。训练无需 API 密钥或 AI Agent。

**CPU 使用方式**。训练器自动检测本机 Python 进程可用的全部逻辑 CPU，每个逻辑 CPU 启动一个搜索进程。指定轮数少于可用核心数时，进程数最多等于本次要求的轮数。只有主进程写入检查点。训练不需要也不调用 GPU。

如果想降低风扇噪声或内存占用，可以限制进程数。使用 `--workers 1` 可切回单进程。按 Ctrl+C 停止后，可在续训时更改进程数，不会重置进度。省略该参数即可重新使用全部可用 CPU。

在对应系统的启动命令末尾追加选项，例如 `--workers 4` 限制为 4 个进程。用 `--rounds 50` 追加 50 轮，或用 `--minutes 60` 运行约 60 分钟，在一轮结束时停止。

- **保存与停止**。主进程按轮次顺序，以原子替换方式自动保存 `.tone/run/checkpoint.json`。按 Ctrl+C 停止，工作进程可能需要一点时间退出。续训从最后保存的下一轮开始，未保存的工作会重新计算。
- **保留最优结果**。检查点保存最佳数值权重、公式、阈值、验证指标和近期搜索状态。验证集宏平均 F1 更高时更新，同分时优先保留更小的程序。进度中的 `rounds_since_best` 表示距上一次刷新最佳结果已完成的轮数。分数可能长期不变，反复按同一验证集选型也可能过拟合。
- **查看进展**。用 `--status` 可核对最佳模型与本地 `src/tone.py` 是否逐字节一致，并查看验证集上识别出的敌意回复数和误报数。用本版续训后，还会按方法显示符合预算的轮数、平均和最高验证宏平均 F1，起始轮次见输出。各组提案不同，这些统计只供观察，不影响选型。存档仍只保存一份完整的获胜模型。
- **后续接手**。训练器不会改写 `tone.py`、生成第二份预测程序、提交 Git 或联系 AI。准备好后，可以直接告诉我“请研究 `.tone/run/checkpoint.json`，根据训练结果更新 `src/tone.py`”。Git 忽略该存档，删除 `.tone` 或更换电脑前请先备份。

同一目录只允许一个训练进程写入。需要单独实验时，启动和查询进度都加 `--run-dir .tone/another-run`。如果数据、随机种子、预算或模型编码发生不兼容的变化，请换用新目录。自备数据时使用 `--data DIR`，目录内放置无表头的 UTF-8 文件 `train.tsv`、`search.tsv`、`dev.tsv`。每行依次是小写标签、制表符和正文。每个文件均须包含三类，规范化后不允许文件内或跨文件重复。

**换电脑续训**。先在新电脑上重新运行 `--setup`，保留原电脑的环境。停止原训练，复制 `.tone/run/checkpoint.json` 到新仓库的相同路径，避免覆盖已有进度。自备数据和自定义种子也要保持一致。程序会检查数据、预算和模型能否复现。自备 TSV 支持 Windows 的 CRLF 换行和 UTF-8 BOM。

### 每轮做什么

1. [训练器](discovery/train.py)按整场讨论划分原 IAC 训练数据，4,837 条用于拟合，1,320 条用于搜索。原开发集的 2,064 条用于选择存档中的最佳结果。历史测试回复和盲标数据都不进入训练。
2. [搜索程序](discovery/frontier/engine.py)改变字符或词的哈希、桶数、聚合方式和回归正则化强度。它从数据拟合数值权重，尝试 2、4、8 位量化，并组合和变异包含数值得分与文本统计量的整数公式。搜索集用于选择公式、阈值和下一轮的父代。
3. 候选程序连同命令行入口必须不超过 1,024 字节。隔离的标准库进程会在验证之前复核搜索分数。[研究方案](research/FRONTIER-PLAN-zh_CN.md)将持续搜索和单独的交叉验证实验分开。训练器及其最佳验证分数都无法证明发现了新算法。

前八轮尝试初始映射，之后每六轮为稀疏单词编号和[组合分数](research/FRONTIER-zh_CN.md#能否把两类特征合成一个分数)各保留一轮。组合模型的单词权重可以拟合原标签，也可以拟合三字节模型剩下的误差。每三轮组合搜索中有一轮尝试[按词数调整](research/FRONTIER-zh_CN.md#短回复与长度调整)。其他轮次也可能继承单词映射。搜索分最高的六个父代保留，其余六个位置优先给不同特征族和计分方式。验证集不参与父代选择。

**从旧检查点继续。** 完成下一轮时，存档会升级到版本 2，沿用最佳模型、计数和父代。旧的分档搜索成绩漏计了 178 字节的公开接口代码，单独保存在 `legacy_kernel_frontier`。新的 `frontier` 从 `frontier_from_round` 指定的轮次起按完整文件计费。正式候选的 1,024 字节上限此前已包含公开接口。迁移到其他电脑时请使用本版或更新的仓库代码。

训练器分批计算特征和验证分数，避免跨回复拼接。每次准备保存新的最佳模型时，程序都会在独立 Python 进程中重新运行完整验证集。复核失败时会停止并保留上一次存档。

工作进程会复用文本特征，并行预先计算后续轮次。如果某一轮改变了用来生成候选的父代模型，训练器就会丢弃依据旧父代算出的后续结果，重新计算相关轮次。这样，工作进程的快慢不会改变搜索顺序。父代频繁变化时，尤其是刚开始训练时，CPU 利用率可能暂时下降。

## 分类算法

[岭回归](discovery/frontier/linear.py)在正则化参数 α = 2048 下拟合出 321 个权重。[量化](discovery/frontier/encoding.py)将绝对值最大的系数缩放到绝对值为 7，再把所有系数四舍五入到最近的整数。321 个权重中有 216 个非零。每个权重加 7 后占 4 位，两个权重共用一个字节。加上末尾空余的 4 位，共 161 字节，再用 zlib 压缩和 Base85 编码。

1. 去掉回复首尾空白，转成小写，再编码为 UTF-8。依次取三个相邻字节 `a, b, c`，按 `(961*a + 31*b + c) % 321` 查表，累加得到 `S`。每次向前移动一个字节，重复出现会重复计分。不同的字节组合也可能映射到同一个位置。
2. 统计英文问号数 `q` 和感叹号数 `e`。[搜索选出的公式](discovery/frontier/formulas.py)依次计算 `P = 16*q // (1+abs(S))`、`A = 16*S // (1+P)`，最后得到 `16*A // (1+abs(S+e))`。每次整除都向下取整。
3. 分数 ≤ −246 判为 `hostile`，≥ 224 判为 `friendly`，其余判为 `neutral`。当回复不含这两种标点时，规则可简化为 `S ≤ −23` 判为敌意，`S ≥ 7` 判为友善。编码后不足三个字节的输入都判为中性。

“Great job.” 的 `S = 8`，得分为 227。“Thank you.” 得分为 −228。将句号换成感叹号后，“Thank you!” 得分变成 −256，被误判为敌意。

## 本地训练结果

检查点共完成 **166,762 轮**，随机种子为 `20261230`。保存的最佳模型来自第 **130,196** 轮，搜索集宏平均 F1 为 0.4685。下表在同一批 IAC 验证回复上比较完整程序，共 348 场讨论、2,064 条回复，标签按[人工评分阈值](research/PROTOCOL-zh_CN.md)划分。

| 程序 | 字节数 | 宏平均 F1 | 准确率 | 识别出的敌意回复 / 276 | 敌意误报 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 早期词表规则 | 1,024 | 0.2925 | 40.0% | 16 | 47 |
| 第 3,713 轮 | 883 | 0.4633 | 51.3% | 88 | 179 |
| 第 25,789 轮 | 977 | 0.4728 | 51.4% | 113 | 250 |
| 第 130,196 轮（当前） | 693 | 0.4736 | 51.6% | 100 | 209 |

**这次最明确的收益是体积缩小。** 新版减少了 284 字节（29.1%），纠正了 306 条误判，同时新增 302 条误判。友善、中性和敌意三类的 F1 分别为 0.5999、0.4790 和 0.3419。与第 25,789 轮相比，宏平均 F1 的差值为 +0.0008。按整场讨论进行 [2,000 次配对重采样](research/estimates.py)得到的 95% 区间为 [−0.0244, +0.0235]。区间包含零，且未计入反复选型的不确定性。本次复核未使用 IAC 和 UCC 的测试集或人工盲标数据。

- **短回复**。按空白分词，最多十个词的 249 条验证回复上，宏平均 F1 从 0.4468 降到 0.3495。其余 1,815 条则从 0.4760 提高到 0.4822。
- **公式对照**。固定同一组权重，在搜索集上重新选取阈值。仅用 `S` 时验证集宏平均 F1 为 0.4676，将 `P` 固定为零时为 0.4734，使用两种标点时为 0.4736。
- **专项检查**。在 77 条反复使用的自编样例上，宏平均 F1 从 0.3813 降到 0.2605。在 36 组[对照句](research/contrasts.tsv)中，两句都判对的组数从 2 组升至 4 组。6 组反讽对照中没有一组全部判对。

准备好环境后，运行下面的[复核测试](tests/test_trainer.py)，可重新拟合选定的权重，并核对预测、分数和差值区间。无需私人存档，也不会重跑完整搜索。

**Windows (PowerShell)**

```powershell
.\.tone\env\Scripts\python.exe -m unittest discover -s tests -p test_trainer.py
```

**macOS / Linux**

```sh
.tone/env/bin/python -m unittest discover -s tests -p test_trainer.py
```

## 比较搜索方法

用原训练集 1,127 场讨论中的 6,157 条回复做[五折交叉验证](research/FRONTIER-zh_CN.md)。在完整程序不超过 1,024 字节的条件下，稀疏单词权重的宏平均 F1 为 **0.4360**，密集岭回归为 0.4130，归档的 997 字节规则为 0.3006。稀疏模型仍然漏掉了 745 条敌意回复中的 558 条。这里评估的是选型方法，所用数据与上面的检查点比较不同。

## 历史基准

以下各表记录[归档对照程序](benchmarks/legacy)的成绩。“Tone” 指加入训练入口前的 997 字节规则版。表中不含当前 693 字节模型的成绩。

### 论坛回复三分类评估

留出集包含 FourForums 的 328 场讨论、1,677 条回复。三类标签由人工态度分数分段得到。标注者能看到上下文，程序只看回复。宏平均 F1 给三个类别相同权重。最后一列列出 199 条敌意回复中判对的数量。

| 方法 | 用过 IAC 训练集 | 源码字节数 | 宏平均 F1 | 准确率 | 识别出的敌意回复 |
| --- | --- | ---: | ---: | ---: | ---: |
| 训练集多数类 | 是 | — | 0.223 | 50.2% | 0 |
| 预设词表 | 否 | 154 | 0.269 | 38.9% | 13 |
| Nano | 否 | 154 | 0.222 | 38.9% | 1 |
| Micro | 否 | 364 | 0.256 | 39.7% | 3 |
| Tone | 否 | 997 | 0.297 | 41.0% | 9 |
| 贪心选词 | 是 | 150 | 0.422 | 46.8% | 75 |
| 量化词特征岭回归 | 是 | 631 | 0.454 | 51.7% | 52 |
| 词频朴素贝叶斯 | 是 | — | 0.390 | 54.3% | 7 |
| 字符 SVM | 是 | — | 0.452 | 53.0% | 54 |

631 字节的[数值预测器](research/frozen/ridge_word.py)学到了 512 个有符号权重。它漏掉了 147 条敌意回复，另误报 93 条。它与 SVM 的分数很接近，调整标签阈值后排名会改变。用过同领域训练数据的方法有额外优势。详见[完整对照、置信区间、消融实验与复现步骤](research/README-zh_CN.md)。

**换到新闻评论。** 在 [4,413 条 UCC 评论](research/TRANSFER-zh_CN.md)中，Tone 找出 108 条敌意评论中的 17 条，误报 103 条（敌意 F1 为 0.149）。量化词版找出 30 条，误报 272 条（0.146）。UCC 判断整条评论是否有敌意，只能评估这一项二分类。

[后续实验](research/POSITION-zh_CN.md)让 622 字节程序区分赞美谁、批评谁。它只覆盖有限句型，500 字节的方向规则也能通过同一组合成测试。

[直接三分类盲标](research/BLIND-zh_CN.md)已固定 150 条新评论，尚未取得独立人工答卷。

### 三分类回归检查

以下将 18、30、29 条自编样例的混淆矩阵相加后计算指标。共 77 条，曾多次用于迭代。相同字节上限下，预设词表由 AI 协助编写，没有根据这次评估结果搜索。它们不代表独立人类专家的表现。

| 方法 | 文件字节数 | 宏平均 F1 | 准确率 |
| --- | ---: | ---: | ---: |
| 始终中性（也是训练集多数类） | — | 0.168 | 33.8% |
| 预设词表 | 154 | 0.329 | 41.6% |
| Nano | 154 | 0.357 | 42.9% |
| 预设词表 | 360 | 0.439 | 48.1% |
| Micro | 364 | 0.374 | 44.2% |
| 预设词表 | 888 | 0.645 | 64.9% |
| Tone | 997 | 0.822 | 81.8% |
| 旧版 | 9,705 | 0.823 | 81.8% |

用 `python3 -m benchmarks.threeway` 查看各子集的结果。原始词表在 [benchmarks/fixed](benchmarks/fixed)。这些回归分数不能证明跨领域泛化。

### 辅助指标 · 攻击与礼貌二分类

表内均为二分类 F1。[旧版](EXPERIMENTS-zh_CN.md)的专用列分别使用攻击模式与礼貌模式。其余各列用三分类结果中的敌意或友善作为正类。

| 预测与标签 | 评论数 | 旧版专用 | 旧版默认 | 997 B | 364 B | 154 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 敌意与任何攻击 · Wikimedia | 22,991 | 0.751 | 0.631 | 0.656 | 0.616 | 0.589 |
| 敌意与针对收件人的攻击 · Wikimedia | 22,991 | 0.682 | 0.631 | 0.615 | 0.593 | 0.558 |
| 友善与礼貌 · 维基百科 | 874 | 0.576 | 0.583 | 0.563 | 0.535 | 0.461 |
| 友善与礼貌 · Stack Exchange | 6,603 | 0.253 | 0.327 | 0.334 | 0.301 | 0.239 |

在 2,721 条被判为人身攻击的评论中，997 字节版漏掉了 1,236 条（45.4%），误报 322 条。旧版攻击模式漏掉 739 条，误报 577 条。这些反复使用的二分类数据无法衡量三分类准确率。[查看所有方法的计数和指标](research/results/proxies.json)。

## 离线验证

**Windows（PowerShell）**

```powershell
py -3.13 -m unittest discover -s tests
py -3.13 -m benchmarks.threeway
```

**macOS / Linux**

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.threeway
```

## 数据与许可

模型保存了从 IAC 回复中学到的数值权重。代码采用 [Apache 2.0](LICENSE) 许可证。文档保持中英文双语，代码、命令行和提交信息使用英文。

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Walker et al. (LREC 2012), [Internet Argument Corpus](https://aclanthology.org/L12-1643/) · [FourForums v1](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1)
