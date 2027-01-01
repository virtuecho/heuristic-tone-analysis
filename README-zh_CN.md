# heuristic-tone-analysis

[English](README.md) | 简体中文 · [训练与迁移](TRAINING-zh_CN.md) · [研究总结](research/HISTORY-zh_CN.md) · [双维实验](research/VECTORS-zh_CN.md)

用一个 **971 字节**的 Python 文件判断一条英文回复是友善、中立还是有敌意。唯一的正式程序 [src/tone.py](src/tone.py) 内含训练所得的数值权重。预测完全离线，只用 Python 标准库，无需神经网络。

971 字节版本与之前的 1,021 字节版本逐条返回相同的类别和分数。[本机计时](research/HISTORY-zh_CN.md)显示，加载后的预测耗时减少约 28%。代价是解码后的权重表多占 187 字节。

## 快速开始

在仓库根目录运行。只做预测时，可以单独复制 `src/tone.py`。训练需要完整仓库。

| 操作 | macOS / Linux | Windows PowerShell |
| --- | --- | --- |
| 预测 | `python3 src/tone.py "Great job."` | `py -3 src\tone.py "Great job."` |
| 首次配置 | `python3.13 src/tone.py --train --setup` | `py -3.13 src\tone.py --train --setup` |
| 启动或续训 | `python3 src/tone.py --train` | `.\.tone\env\Scripts\python.exe src\tone.py --train` |
| 查看进度 | `python3 src/tone.py --train --status` | `.\.tone\env\Scripts\python.exe src\tone.py --train --status` |
| 与正式版对比 | `python3 src/tone.py --train --review` | `.\.tone\env\Scripts\python.exe src\tone.py --train --review` |

默认使用全部可用 CPU 持续训练。每轮自动保存到 `.tone/run/checkpoint.json`。按 **Ctrl+C** 停止，下次运行同一命令即可续训。用 `--review` 查看最佳模型改对了多少条、又把多少条改错了。训练和对比都不会覆盖正式版。换电脑时需另外复制检查点，详见[训练指南](TRAINING-zh_CN.md)。

### Python 调用

```python
from src.tone import predict

predict("Great job.")              # friendly
predict("Can we meet tomorrow?")  # neutral
predict("You are an idiot!")      # hostile

predict("that seems good to me.", scores=True)  # (88, 80)
predict("That seems good to me.", scores=True)  # (88, 90)
```

## 两个维度怎样配合

默认返回类别。传入 `scores=True` 会返回整数对 `(方向分, 中立半宽)`，数值不代表概率。

**方向**来自连续三个字节的片段、词的散列编号以及感叹号和数字的组合。**中立范围**随首字符是否大写而变。方向落在中立范围内时返回 `neutral`，超出后分别返回 `friendly` 或 `hostile`。两部分由训练数据选出，第二个维度对结果的影响较小。

例如，`that seems good to me.` 和 `That seems good to me.` 的方向分都是 88，中立范围的上限分别为 80 和 90。前者判为友善，后者判为中立。这也暴露了模型对书写习惯的敏感性。

为减轻短句分数放大的问题，归一化分母取「词数加一」和训练所得下限 5 中较大的值。小写的 `please` 从敌意改为中立，但 `sounds good.` 也从友善变成了中立。

## 表现与限制

在反复用于选型的 2,064 条验证回复上，当前模型准确率为 **53.34%**，三类宏 F1 为 **0.4951**。与第 685,742 轮相比，训练器学到的长度下限只影响不足四个词的回复，多判对 2 条。敌意命中仍为 108/276，误报由 184 降至 181。

按讨论分组重训后，宏 F1 从 0.4406 升至 0.4445。短回复中，误报减少了 40 条，同时少识别出 5 条敌意回复。模型仍会把 `Thank you!` 判为敌意。请勿据此自动处罚用户。

在 6,157 条训练回复的[分组对照](research/OBSERVATIONS-zh_CN.md)中，冻结方向后，可变中立半宽比固定半宽多判对 54 条。宏 F1 差值的区间包含零，换到新讨论时收益仍不确定。可用 `--review` 在自己的训练结果上复核这个对照。

[研究总结](research/HISTORY-zh_CN.md)解释体积上限、训练数据、误差和历史结果。[复现实验](research/VECTORS-zh_CN.md)比较单轴、双轴及不同字节预算。

## 数据与许可

模型保存了从 IAC 回复中学到的数值权重。代码采用 [Apache 2.0](LICENSE) 许可证。文档保持中英文双语，代码、命令行和提交信息使用英文。

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Walker et al. (LREC 2012), [Internet Argument Corpus](https://aclanthology.org/L12-1643/) · [FourForums v1](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1)
