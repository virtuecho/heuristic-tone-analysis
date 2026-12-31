# 实验一至五 · 历史对照版本

[English](./EXPERIMENTS.md) | 简体中文

[当前正式版](README-zh_CN.md) · [研究总结](research/HISTORY-zh_CN.md)

本页记录旧版及其评测命令。只需 Python 3.9+ 标准库。项目采用 [Apache 2.0](LICENSE) 许可证。

**复现旧版时只需复制 [reference.py](benchmarks/reference.py) 一个文件。** 整个文件为 9,705 字节，包含规则、27 条短语、108 条礼貌度线索和 485 条攻击线索。数字权重与词表存放在同一个 Base85 字符串中，启动时通过 zlib 解压并读取 JSON。程序不执行字符串里的代码，也不需要外部模型、训练数据或网络。

[查看攻击识别评估](#attacks) · [复现礼貌度实验](#experiment-4)

## 快速上手

在仓库根目录运行以下命令。

```sh
python3 benchmarks/reference.py "Please shut up."
```

```json
{"label": "hostile", "score": -1, "evidence": {"courtesy": "please", "attack": "shut up"}}
```

也可以在 Python 中直接调用。

```python
from benchmarks.reference import analyze

print(analyze("I disagree."))
```

默认返回友善、中性或敌意。加上 `--explain` 可查看匹配线索的分值。`--attack` 检测文本是否含有攻击性语言，包括引用；`--politeness` 单独判断英文请求的礼貌度。三个入口共用同一个文件。以下命令以隔离模式运行，并禁用第三方包。

```sh
python3 -I -S benchmarks/reference.py --explain "You are a disgusting liar."
python3 -I -S benchmarks/reference.py --attack "You are a disgusting liar."
python3 -I -S benchmarks/reference.py --politeness "Could you help me?"
```

## 综合判断

程序先屏蔽成对双引号中的内容和部分局部否定，再应用下表的基础规则。若攻击总分至少 60 且单条线索至少 16 分，程序会优先判为敌意。基础分为零时，程序尝试上下文短语投票；没有明确结果时，礼貌度超过 225 分可判为友善。这些分数属于不同量表，不能直接相加。

程序统一大小写、撇号和空白后，用正则表达式查找三类线索。每类只计分一次，`evidence` 保留该类首个有效匹配。

| 线索 | 示例 | 分值 |
| --- | --- | ---: |
| 礼貌 | please | +2 |
| 催促 | hurry up | −1 |
| 攻击 | shut up | −3 |

“Please shut up.” 得分为 2 − 3 = −1，判为敌意。正分表示友善，负分表示敌意，零分表示中性。没有匹配时也返回中性，例如 “I’m sad.” 和 “I disagree.”。悲伤和分歧本身不代表敌意。分数不表示概率。

## 实验一 · 规则权重

```sh
python3 -m discovery.search
python3 -m unittest discover -s tests
python3 -m benchmarks.evaluate
```

第一版固定三类规则，只搜索权重。搜索程序在 15 条开发样例上比较 125 种组合，先选宏平均 F1 最高的组合，再比较准确率，仍并列时选权重绝对值之和最小的组合。程序只打印推荐值。部署时只需 [reference.py](benchmarks/reference.py)，其中已写入选出的权重 `(2, -1, -3)`。

原版的两个 TSV 文件均为本项目自编英文例句，每行用制表符分隔标签和文本。只用 [开发集](datasets/dev.tsv) 调整规则和参数。[测试集](datasets/test.tsv) 每类 6 条，仅用于评估。若根据测试错误改进规则，下一轮请另备未见样本。

| 方法 | 测试准确率 | 宏平均 F1 |
| --- | ---: | ---: |
| 全部预测中性 | 33.3% | 0.167 |
| 第一版 | 83.3% (15/18) | 0.837 |

评估脚本还报告源码字节数、重复运行的平均单句耗时，以及单批推理时 `tracemalloc` 追踪到的峰值内存分配量。后者不含解释器启动及模块导入开销。

## 局限

小样本仅用于验证流程。程序把 “Are we meeting right now?” 中的时间表达误当成催促，也漏掉了 “That was very thoughtful of you.” 的友善和 “You clearly have no brain.” 的敌意。它只处理少数否定形式，无法可靠判断反讽、引用和对话上下文。目前只支持英文，中文等其他语言即使输出中性也没有参考意义。

## 实验二 · 自动发现短语

运行 `python3 -m discovery.phrases` 查看学到的规则、评分和预测发生变化的句子。

程序从 48 条自编[训练样例](datasets/train.tsv)中统计连续 1 至 4 个词的片段。每个片段必须出现在至少两条消息中，且这些消息全部友善或全部带有敌意。如果较长短语和较短片段覆盖完全相同的消息，就删除较短片段。程序共发现 17 条规则，包括 “kind of you” 和 “spare me”。实验只对原判为中性的句子应用这些规则。命中结果冲突时仍判为中性。

| 评估集 | 原版答对数 | 加入短语后答对数 | 宏平均 F1 变化 |
| --- | ---: | ---: | ---: |
| 原测试集 | 15/18 | 15/18 | 0.837 → 0.837 |
| [挑战集](datasets/challenge.tsv) | 13/30 | 19/30 | 0.385 → 0.648 |

挑战集由本次实验新编的句子组成，包含训练短语在新语境中的用法。结果只能说明短语复用的效果，无法代表真实对话中的表现。新规则纠正了 9 条预测，也把 3 条中性句误判为敌意，分别涉及小丑的字面含义、引用和否定。例如 “You're not a fool.” 命中了 “a fool”。两个评估集都不参与训练。

## 实验三 · 学习上下文例外

运行 `python3 -m discovery.context` 比较三个版本并查看剩余误判。

[新增的 49 条训练样例](datasets/context_train.tsv)中，24 条友善或敌意消息参与短语发现，25 条中性消息仅用于学习例外。新增短语至少包含三个词。程序共得到 27 条短语规则，匹配时从左到右优先选最长的短语，跳过重叠片段。

每次匹配预先提取两类特征，即前一个词和短语是否位于成对双引号内。如果某个特征出现在至少两条不同的训练消息中，且这些消息全部中性，就忽略本次匹配的投票。程序从 97 条训练消息中选出了双引号和四个前置词（`not`、`aren't`、`a`、`the`）。同一句中的其他匹配仍可投票。

| 答对数 | 实验二 | 扩充短语 | 加入例外 |
| --- | ---: | ---: | ---: |
| 原测试集 | 15/18 | 15/18 | 15/18 |
| 上轮挑战集 | 19/30 | 19/30 | 22/30 |
| [新上下文测试集](datasets/context_test.tsv) | 15/29 | 16/29 | 24/29 |
| 新上下文测试集宏平均 F1 | 0.508 | 0.486 | 0.828 |

旧数据集用于回归检查。新样例针对这些语境编写，复用了训练短语，统计前已剔除一条重复句。例外规则仍会漏掉 “isn't” 等未学过的否定形式，也无法修正原分类器对引号内 “shut up” 的判断。谈论徒步时，“take a hike” 仍可能被误判为侮辱。

<a id="experiment-4"></a>

## 实验四 · 英文请求的礼貌度

```sh
python3 benchmarks/reference.py --politeness --explain "Could you help me?"
```

程序加载[自动学到的 108 条线索](benchmarks/reference.py)，离线运行，无需第三方依赖。示例中，`could` 加 259 分，`help` 加 313 分，句末问号减 15 分。每条线索只计一次。总分 557 超过 225，判为礼貌（`polite`）。低于 −200 判为不礼貌（`impolite`），其余判为中性（`neutral`）。`^` 和 `$` 分别表示文本开头和结尾。

**适用范围。** 本实验预测斯坦福礼貌度语料的 `Binary` 标签。仅为比较，旧分类器的友善、中性和敌意分别映射为 1、0 和 −1。生硬的请求可能被评为不礼貌，却未必具有敌意。原语气识别任务使用 `benchmarks/reference.py`。

| 方法 | 维基百科准确率 | 维基百科宏平均 F1 | Stack Exchange 准确率 | Stack Exchange 宏平均 F1 |
| --- | ---: | ---: | ---: | ---: |
| 始终预测中性 | 49.2% | 0.220 | 50.0% | 0.222 |
| 第一版 | 55.5% | 0.408 | 48.7% | 0.312 |
| 实验三 | 55.7% | 0.416 | 48.7% | 0.320 |
| 自动学习线索 | 57.9% | 0.553 | 48.6% | 0.404 |

模型在维基百科上识别出了 55.3% 的礼貌请求，在 Stack Exchange 上只识别出 18.1%。跨平台测试的宏平均 F1 提高了，但准确率低于始终预测中性的基线。

**复现实验。** 训练脚本只使用维基百科。统一大小写、撇号和空白后，按文本的稳定哈希分组，保证相同文本落入同一组。训练集 2,609 条，开发集 870 条，测试集 874 条。程序反复选择至少在 5 条训练消息中出现过的单个词元或连续两至三个词元，拟合剩余的标签误差。开发集宏平均 F1 决定训练步数和两个阈值。评估脚本使用维基百科留出集和 6,603 条 Stack Exchange 请求，并排除与维基百科重复的文本。程序校验压缩包版本，仓库只保存学到的权重和阈值。请在项目根目录使用 Python 3.9+、curl 和 Unix shell 运行以下命令。

```sh
data=$(mktemp -d)
for name in wikipedia-politeness-corpus stack-exchange-politeness-corpus; do
  curl -fsSL --proto '=https' "https://zissou.infosci.cornell.edu/convokit/datasets/$name/$name.zip" -o "$data/$name.zip"
done
python3 -m discovery.politeness "$data" --export "$data/model.json"
python3 -m benchmarks.politeness "$data" --model "$data/model.json"
```

**数据来源。** Danescu-Niculescu-Mizil 等人（ACL 2013）的斯坦福礼貌度语料，由 ConvoKit 分发。版权 © 2017–2020 The ConvoKit Developers。模型保存了从维基百科部分计算得到的统计量。以下是语料文档和许可链接。

[Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### 只调整两个阈值有帮助吗？

完成上面的下载后运行 `python3 -m benchmarks.transfer "$data"`。本次探索在已评估的 Stack Exchange 语料上做十折交叉验证。归一化后相同的文本始终在同一折。每折轮流作为测试集，下一折用于校准，其余八折用于从头训练。只调阈值的版本保留维基百科权重。两种适配方法均在同一开发折上优化宏平均 F1。

| 版本 | 准确率 | 宏平均 F1 | 礼貌请求召回率 |
| --- | ---: | ---: | ---: |
| 固定维基百科模型 | 48.6% | 0.404 | 18.1% |
| 只调阈值 | 45.9% | 0.424 | 41.6% |
| 在 Stack Exchange 上重训 | 46.5% | 0.428 | 33.7% |

以上指标汇总了全部 6,603 条请求的预测结果。校准后能找出更多礼貌请求，但中性请求召回率从 72.0% 降至 56.6%。两个版本均未替换仓库模型。这些结果使用了目标平台的标注数据，应与上面的跨平台测试分开解读。

<a id="attacks"></a>

## 实验五 · 人身攻击与语气

使用 Wikimedia 的官方训练、开发和测试划分。按这个顺序保留每条归一化文本的第一次出现，丢弃空文本。训练集 69,295 条，开发集 23,016 条，测试集 22,991 条。攻击和针对收件人的攻击分别按各自标签的严格多数票判定。

程序从训练集提取出现至少 30 次的词元和相邻词元对，按与攻击标签的关联强度排序。逐条拟合带正则化的线性权重并量化为整数。开发集上比较七种规模，选取攻击 F1 距最佳值不超过 0.005 的最小版本。单独攻击检测的总分阈值是 20。综合语气模式还用针对收件人的标注优化 F0.5，要求总分和最强线索同时达到阈值，优先控制误报。

| 测试目标 | 预测方式 | 精确率 | 召回率 | F1 |
| --- | --- | ---: | ---: | ---: |
| 含攻击语言 | 第一版敌意 | 0.573 | 0.131 | 0.214 |
| 含攻击语言 | `--attack` | 0.775 | 0.728 | 0.751 |
| 针对收件人 | 第一版敌意 | 0.401 | 0.143 | 0.211 |
| 针对收件人 | `--attack` | 0.574 | 0.840 | 0.682 |
| 针对收件人 | 默认敌意 | 0.620 | 0.642 | 0.631 |

测试集中有 268 条评论至少被两人标为引用攻击，且没有多数人判定其攻击收件人。单独攻击检测标记了其中 56 条，默认模式标记了 33 条。这些二分类结果无法衡量三分类的整体准确率。

沿用实验四的临时目录和礼貌度模型。以下命令校验下载文件、评估仓库版本，并生成一份新的单文件程序。中间 JSON 只供打包使用。

```sh
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554634 -o "$data/attack_annotated_comments.tsv"
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554637 -o "$data/attack_annotations.tsv"
python3 -m benchmarks.attacks "$data"
python3 -m discovery.attacks "$data" --export "$data/attack.json"
python3 -m discovery.pack "$data/model.json" "$data/attack.json" "$data/tone.py"
python3 -I -S "$data/tone.py" --explain "Could you help me?"
```

Ellery Wulczyn, Nithum Thain and Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [Wikimedia Detox, CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License).

## 贡献指南

项目文档提供中英文两个版本。代码、注释、文档字符串、提交信息和命令行界面均使用英文。
