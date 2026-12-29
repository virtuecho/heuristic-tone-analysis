# heuristic-tone-analysis

[English](./README.md) | **简体中文**

**一个函数，包含权重共 1,018 字节。** 只需复制 [src/tone.py](src/tone.py)，用 Python 3.9+ 即可离线识别英文短句的语气。仅依赖标准库。

```sh
python3 src/tone.py "Could you please shut up?"
# hostile
```

```python
from src.tone import predict

predict("Thank you!")          # friendly
predict("I disagree.")         # neutral
predict("Please shut up.")     # hostile
```

## 工作原理

Base85 字符串里存放了用 zlib 压缩的 91 个词和短语。每组的序号从零开始，减去四就是该组的权重。程序先屏蔽成对双引号中的内容和简单否定，再把命中的权重相加，**每个分值只计一次**。总分至少为 2 时判为友善，至多为 −2 时判为敌意，其余判为中性。

例如 “Could you please shut up?” 中的 `could`、`could you` 和 `please` 都属于 +2 组，只加一次。再算上 `shut up` 的 −4，结果是 −2。这样重复的礼貌用语就不会掩盖直接的攻击。

[搜索程序](discovery/compact.py)先固定来自早期规则和实验的 50 条线索，再根据攻击、礼貌度和三分类样例的训练误差，选出另外 41 条线索及其整数权重。在**整个文件不超过 1,024 字节**的限制下，程序按三项开发集 F1 的总和选择版本。候选词表和排除项包含人工选择。

## 压缩的代价

[旧版](EXPERIMENTS-zh_CN.md)有 13 个函数，文件大小为 9,705 字节。新版缩小了 89.5%。下表使用两版默认的三分类输出，每次对照一个二分类目标计算 F1。

| 预测与数据集标签的对应关系 | 评论数 | 旧版 F1 | 精简版 F1 |
| --- | ---: | ---: | ---: |
| 敌意与任何攻击 · Wikimedia | 22,991 | 0.631 | 0.613 |
| 敌意与针对收件人的攻击 · Wikimedia | 22,991 | 0.631 | 0.589 |
| 友善与礼貌 · 维基百科 | 874 | 0.583 | 0.564 |
| 友善与礼貌 · Stack Exchange | 6,603 | 0.327 | 0.332 |

对照任何攻击标签，精确率从 78.8% 提高到 82.4%，召回率从 52.6% 降至 48.8%。精简版会漏掉约一半标注为攻击的评论。这些数据集已用于前几轮评估，本次用作回归检查。这些代理指标无法说明整体三分类准确率。反讽、引用和陌生表达仍容易误判。

**接口变更。** `predict(text)` 返回标签字符串。需要旧版 JSON 输出、`analyze`、`--explain`、`--attack` 或 `--politeness` 时，请使用 [benchmarks/reference.py](benchmarks/reference.py)。

## 验证和重新生成

在仓库根目录运行离线测试和本地评估。

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.evaluate
```

可选的复现实验需要下载以下公开语料。搜索程序使用对照版本中保存的候选词表，以及语料的训练集与开发集。最后一条命令比较仓库中提交的两个版本。部署时无需这些临时数据文件。

```sh
data=$(mktemp -d)
for name in wikipedia-politeness-corpus stack-exchange-politeness-corpus; do
  curl -fsSL --proto '=https' "https://zissou.infosci.cornell.edu/convokit/datasets/$name/$name.zip" -o "$data/$name.zip"
done
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554634 -o "$data/attack_annotated_comments.tsv"
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554637 -o "$data/attack_annotations.tsv"
python3 -m discovery.compact "$data" "$data/tone.py" --budget 1024
python3 -I -S "$data/tone.py" "Thank you!"
python3 -m benchmarks.compact "$data"
```

## 数据与许可

模型保存了从语料中提取的短语分组。代码采用 [Apache 2.0](LICENSE) 许可证。文档保持中英文双语，代码、命令行和提交信息使用英文。

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
