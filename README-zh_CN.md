# heuristic-tone-analysis

[English](./README.md) | 简体中文

[`src/tone.py`](src/tone.py) 是唯一的用户入口。它将英文消息分为 `friendly`（友善）、`neutral`（中性）和 `hostile`（敌意）。完整文件为 1,024 个 UTF-8 字节，包含预测代码、压缩词表和命令行入口。训练需要仓库中的其他文件。体积统计不含解释器、训练代码、数据集和检查点。

当前预测器采用加权词表规则。在[论坛评估](research/README-zh_CN.md)中，它只识别出 199 条敌意回复中的 9 条。请勿据此处罚用户。本地训练器会搜索数值算法，训练时无需调用语言模型。

## 预测

下面的命令都在仓库根目录运行。只做离线预测时，复制 `tone.py` 一个文件即可，使用 Python 3.9+ 标准库。

```sh
python3 src/tone.py "Please shut up."
```

```python
from src.tone import predict

predict("Thank you!")          # friendly
predict("I disagree.")         # neutral
predict("Please shut up.")     # hostile
```

## 启动或继续本地训练

**已准备好环境时，只需这一条命令。** 默认会一直搜索，直到你主动停止。请保持终端开启，电脑不要进入睡眠。

```sh
python3 src/tone.py --train
```

**新克隆的仓库首次使用**时，需要 Python 3.13、venv、curl 和网络。先执行下面的命令一次，将[训练依赖](research/requirements.txt)装入 `.tone/env`，并将三份 IAC 公开数据下载至 `.tone/data` 后校验。准备完成即退出，之后执行上面的训练命令。训练期间不需要 API 密钥、AI Agent 或网络连接。

```sh
python3.13 src/tone.py --train --setup
```

- **保存与停止**。每完成一轮，程序会以原子替换方式自动保存 `.tone/run/checkpoint.json`。按 Ctrl+C 停止。上一轮完整结果会保留，未完成的一轮下次重试。再次运行同一条命令即可续训。
- **查看进度**。另开终端执行下面第一条命令。后两条是可选的限时运行方式，分别用于追加 50 轮或运行约 60 分钟，在一轮结束时停止。
- **保留最优结果**。检查点保存最佳数值权重、公式、阈值、验证指标和近期搜索状态。验证集宏平均 F1 更高时更新，同分时优先保留更小的程序。分数可能长期不变，反复按同一验证集选型也可能过拟合。
- **后续接手**。训练器不会改写 `tone.py`、生成第二份预测程序、提交 Git 或联系 AI。准备好后，可以直接告诉我“请研究 `.tone/run/checkpoint.json`，根据训练结果更新 `src/tone.py`”。Git 忽略该存档，删除 `.tone` 或更换电脑前请先备份。

```sh
python3 src/tone.py --train --status
python3 src/tone.py --train --rounds 50
python3 src/tone.py --train --minutes 60
```

同一目录只允许一个训练进程写入。需要单独实验时，启动和查询进度都加 `--run-dir .tone/another-run`。如果数据、随机种子、预算或模型编码发生不兼容的变化，请换用新目录。自备数据时使用 `--data DIR`，目录内放置无表头的 UTF-8 文件 `train.tsv`、`search.tsv`、`dev.tsv`。每行依次是小写标签、制表符和正文。每个文件均须包含三类，规范化后不允许文件内或跨文件重复。

### 每轮做什么

1. [训练器](discovery/train.py)按整场讨论划分原 IAC 训练数据，4,837 条用于拟合，1,320 条用于搜索。原开发集的 2,064 条用于选择存档中的最佳结果。历史测试回复和盲标数据都不进入训练。
2. [搜索程序](discovery/frontier/engine.py)改变字符或词的哈希、桶数、聚合方式和回归正则化强度。它从数据拟合数值权重，尝试 2、4、8 位量化，并组合和变异包含数值得分与文本统计量的整数公式。搜索集用于选择公式、阈值和下一轮的父代。
3. 候选程序连同命令行入口必须不超过 1,024 字节。隔离的标准库进程会在验证之前复核搜索分数。[研究方案](research/FRONTIER-PLAN-zh_CN.md)将持续搜索和单独的交叉验证实验分开。训练器及其最佳验证分数都无法证明发现了新算法。

## 当前预测规则

Base85 字符串中包含 88 条压缩线索。程序先屏蔽成对双引号内的文字和部分否定表达，再按整词匹配。至少三个字母的词根可以匹配常见词尾，例如 `clown` 也能匹配 `clowns`。每组的权重为从零开始的序号减六，**每个分值只计一次**。总分至少为 2 判为友善，至多为 −3 判为敌意，其余判为中性。

- “Could you please shut up?” 中 `could` 和 `please` 同属 +3 组，再加上 `you` 的 −1 和 `shut up` 的 −6，合计 −4。
- “You are stupid.” 中 `you` 的 −1 和 `stupid` 的 −2 合计 −3。两者单独出现时都不足以判为敌意。仅凭同句出现仍可能误判，例如 “You found a stupid bug.”。

[搜索程序](discovery/compact.py)从 54 条固定线索出发，按训练误差选取整数权重，同时删除同分的重复短语。程序比较三项开发集 F1 的总和，并把整个文件限制在 1,000 字节内。初始规则和候选词表包含人工选择。

## 论坛回复三分类评估

以下各表复现[历史基线](benchmarks/legacy)。997 字节版和当前程序使用相同的预测规则，历史体积不含新增的训练入口。旧程序只用于研究对照。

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

## 三分类回归检查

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

## 辅助指标 · 攻击与礼貌二分类

表内均为二分类 F1。[旧版](EXPERIMENTS-zh_CN.md)的专用列分别使用攻击模式与礼貌模式。其余各列用三分类结果中的敌意或友善作为正类。

| 预测与标签 | 评论数 | 旧版专用 | 旧版默认 | 997 B | 364 B | 154 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 敌意与任何攻击 · Wikimedia | 22,991 | 0.751 | 0.631 | 0.656 | 0.616 | 0.589 |
| 敌意与针对收件人的攻击 · Wikimedia | 22,991 | 0.682 | 0.631 | 0.615 | 0.593 | 0.558 |
| 友善与礼貌 · 维基百科 | 874 | 0.576 | 0.583 | 0.563 | 0.535 | 0.461 |
| 友善与礼貌 · Stack Exchange | 6,603 | 0.253 | 0.327 | 0.334 | 0.301 | 0.239 |

在 2,721 条被判为人身攻击的评论中，997 字节版漏掉了 1,236 条（45.4%），误报 322 条。旧版攻击模式漏掉 739 条，误报 577 条。这些反复使用的二分类数据无法衡量三分类准确率。[查看所有方法的计数和指标](research/results/proxies.json)。

## 离线验证

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.threeway
```

## 数据与许可

模型保存了从语料中提取的短语分组。代码采用 [Apache 2.0](LICENSE) 许可证。文档保持中英文双语，代码、命令行和提交信息使用英文。

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Walker et al. (LREC 2012), [Internet Argument Corpus](https://aclanthology.org/L12-1643/) · [FourForums v1](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1)
