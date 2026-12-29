# heuristic-tone-analysis

[English](./README.md) | 简体中文

把**英文关键词规则**写进 154 到 997 字节的 Python 文件，能识别多少语气？三个发布版分别匹配子串、单词或带权重的短语组。文件大小包含词表和运行代码。语言模型协助了编程，本实验没有证明发现了新算法、实现了语义理解或从语言模型获得独立收益。

**在[外部论坛评估](research/README-zh_CN.md)中，997 字节版只识别出 199 条敌意回复中的 9 条。** 本项目用于研究代码体积，请勿据此对用户作出处罚。

**推荐使用 [src/tone.py](src/tone.py)。** 三个版本都在 `src/`，任选一个文件即可用 Python 3.9+ 离线运行，无需导出、训练或安装依赖。它们都提供 `predict(text)`，识别英文短句的语气。

| 文件 | 大小（含权重） | 用途 | 命令行入口 |
| --- | ---: | --- | --- |
| [tone.py](src/tone.py) | 997 字节 | 默认版，处理部分否定和引用 | 有 |
| [micro.py](src/micro.py) | 364 字节 | 按完整词和短语匹配 | 有 |
| [nano.py](src/nano.py) | 154 字节 | 极简版，按子串匹配 | 仅供导入 |

在仓库根目录任选一条命令，示例均输出 `hostile`。

```sh
python3 src/tone.py "Please shut up."
python3 src/micro.py "Please shut up."
python3 -c 'from src.nano import predict; print(predict("Please shut up."))'
```

```python
from src.tone import predict

predict("Thank you!")          # friendly
predict("I disagree.")         # neutral
predict("Please shut up.")     # hostile
```

## 工作原理

Base85 字符串中包含 88 条压缩线索。程序先屏蔽成对双引号内的文字和部分否定表达，再按整词匹配。至少三个字母的词根可以匹配常见词尾，例如 `clown` 也能匹配 `clowns`。每组的权重为从零开始的序号减六，**每个分值只计一次**。总分至少为 2 判为友善，至多为 −3 判为敌意，其余判为中性。

- “Could you please shut up?” 中 `could` 和 `please` 同属 +3 组，再加上 `you` 的 −1 和 `shut up` 的 −6，合计 −4。
- “You are stupid.” 中 `you` 的 −1 和 `stupid` 的 −2 合计 −3。两者单独出现时都不足以判为敌意。仅凭同句出现仍可能误判，例如 “You found a stupid bug.”。

[搜索程序](discovery/compact.py)从 54 条固定线索出发，按训练误差选取整数权重，同时删除同分的重复短语。程序比较三项开发集 F1 的总和，并把整个文件限制在 1,000 字节内。初始规则和候选词表包含人工选择。

## 使用精简版

上面的 Python 示例可将导入行换成 `from src.micro import predict` 或 `from src.nano import predict`。如果只复制了 `nano.py` 到自己脚本所在的目录，使用 `from nano import predict`。

两个精简版的源码都包含英文辱骂词，且不处理否定和引用。`micro.py` 的两组线索分别计 +1 和 −2 分，同时命中时判为敌意。`nano.py` 优先检查攻击性片段，其次检查友善片段，未命中时返回中性。子串匹配容易误判。

## 论坛回复三分类评估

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

**接口变更。** `predict(text)` 返回标签字符串。需要旧版 JSON 输出、`analyze`、`--explain`、`--attack` 或 `--politeness` 时，请使用 [benchmarks/reference.py](benchmarks/reference.py)。

## 验证和重新生成

在仓库根目录运行离线测试和本地评估。

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.threeway
```

可选的复现实验需要下载以下公开语料。如果 Figshare 拒绝下载，请参阅[复现说明](research/README-zh_CN.md)。搜索程序使用对照版本中保存的候选词表，以及语料的训练集与开发集。最后一条命令对比各版默认预测、固定词典和专用模式。部署时无需这些临时数据文件。

```sh
data=$(mktemp -d)
python3 -m research.download "$data" --with-proxies
python3 -m discovery.compact "$data" "$data/tone.py" --budget 1000
python3 -I -S "$data/tone.py" "Thank you!"
python3 -m discovery.micro "$data/micro.py" --train "$data"
python3 -m discovery.micro "$data/nano.py" --budget 154 --train "$data"
python3 -m benchmarks.compact "$data"
```

## 数据与许可

模型保存了从语料中提取的短语分组。代码采用 [Apache 2.0](LICENSE) 许可证。文档保持中英文双语，代码、命令行和提交信息使用英文。

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Walker et al. (LREC 2012), [Internet Argument Corpus](https://aclanthology.org/L12-1643/) · [FourForums v1](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1)
