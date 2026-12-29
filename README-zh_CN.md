# heuristic-tone-analysis

[English](./README.md) | 简体中文

用一个 Python 文件离线判断英文短句的语气。只需 Python 3.9+ 标准库。项目采用 [Apache 2.0](LICENSE) 许可证。

## 快速上手

在仓库根目录运行以下命令。

```sh
python3 src/tone.py "Please shut up."
```

```json
{"label": "hostile", "score": -1, "evidence": {"courtesy": "please", "attack": "shut up"}}
```

也可以在 Python 中直接调用。

```python
from src.tone import analyze

print(analyze("I disagree."))
```

## 评分方式

程序统一大小写、撇号和空白后，用正则表达式查找三类线索。每类只计分一次，`evidence` 保留该类首个有效匹配。

| 线索 | 示例 | 分值 |
| --- | --- | ---: |
| 礼貌 | please | +2 |
| 催促 | hurry up | −1 |
| 攻击 | shut up | −3 |

“Please shut up.” 得分为 2 − 3 = −1，判为敌意。正分表示友善，负分表示敌意，零分表示中性。没有匹配时也返回中性，例如 “I’m sad.” 和 “I disagree.”。悲伤和分歧本身不代表敌意。分数不表示概率。

## 复现实验

```sh
python3 -m discovery.search
python3 -m unittest discover -s tests
python3 -m benchmarks.evaluate
```

第一版固定三类规则，只搜索权重。搜索程序在 15 条开发样例上比较 125 种组合，先选宏平均 F1 最高的组合，再比较准确率，仍并列时选权重绝对值之和最小的组合。程序只打印推荐值。部署时只需 [tone.py](src/tone.py)，其中已写入选出的权重 `(2, -1, -3)`。

两个 TSV 文件均为本项目自编英文例句，每行用制表符分隔标签和文本。只用 [开发集](datasets/dev.tsv) 调整规则和参数。[测试集](datasets/test.tsv) 每类 6 条，仅用于评估。若根据测试错误改进规则，下一轮请另备未见样本。

| 方法 | 测试准确率 | 宏平均 F1 |
| --- | ---: | ---: |
| 全部预测中性 | 33.3% | 0.167 |
| 第一版 | 83.3% (15/18) | 0.837 |

评估脚本还报告源码字节数、重复运行的平均单句耗时，以及单批推理时 `tracemalloc` 追踪到的峰值内存分配量。后者不含解释器启动及模块导入开销。

## 局限

小样本仅用于验证流程。程序把 “Are we meeting right now?” 中的时间表达误当成催促，也漏掉了 “That was very thoughtful of you.” 的友善和 “You clearly have no brain.” 的敌意。它只处理少数否定形式，无法可靠判断反讽、引用和对话上下文。目前只支持英文，中文等其他语言即使输出中性也没有参考意义。

## 贡献指南

项目文档提供中英文两个版本。代码、注释、文档字符串、提交信息和命令行界面均使用英文。
