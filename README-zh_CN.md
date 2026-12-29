# heuristic-tone-analysis

[English](./README.md) | **简体中文**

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

## 同口径评估

[早期对照版](EXPERIMENTS-zh_CN.md)为 9,705 字节，含 13 个函数。下表对照各版的默认三分类结果，每行按一个二分类目标计算 F1。

| 预测与标签 | 评论数 | 9,705 B | 997 B | 364 B | 154 B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 敌意与任何攻击 · Wikimedia | 22,991 | 0.631 | 0.656 | 0.616 | 0.589 |
| 敌意与针对收件人的攻击 · Wikimedia | 22,991 | 0.631 | 0.615 | 0.593 | 0.558 |
| 友善与礼貌 · 维基百科 | 874 | 0.583 | 0.563 | 0.535 | 0.461 |
| 友善与礼貌 · Stack Exchange | 6,603 | 0.327 | 0.334 | 0.301 | 0.239 |

相较上一版（1,018 字节），任何攻击的召回率从 48.8% 提升到 54.6%，精确率从 82.4% 降至 82.2%。这些数据集已多次使用，适合回归检查。代理指标无法说明整体三分类准确率。

**接口变更。** `predict(text)` 返回标签字符串。需要旧版 JSON 输出、`analyze`、`--explain`、`--attack` 或 `--politeness` 时，请使用 [benchmarks/reference.py](benchmarks/reference.py)。

## 验证和重新生成

在仓库根目录运行离线测试和本地评估。

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.evaluate
```

可选的复现实验需要下载以下公开语料。搜索程序使用对照版本中保存的候选词表，以及语料的训练集与开发集。最后一条命令比较仓库中的四个版本。部署时无需这些临时数据文件。

```sh
data=$(mktemp -d)
for name in wikipedia-politeness-corpus stack-exchange-politeness-corpus; do
  curl -fsSL --proto '=https' "https://zissou.infosci.cornell.edu/convokit/datasets/$name/$name.zip" -o "$data/$name.zip"
done
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554634 -o "$data/attack_annotated_comments.tsv"
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554637 -o "$data/attack_annotations.tsv"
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
