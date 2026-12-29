# 直接标注三类语气

[English](BLIND.md) | 简体中文 · [主要研究](README-zh_CN.md)

**当前尚待独立读者标注，没有本批次的成绩。** [抽样清单](civil.json)在运行任何预测之前固定了 150 条评论。真实评论可能包含冒犯性内容或个人信息，请妥善保管表单与答卷。页面不会联网提交数据。

## 给标注者

用浏览器打开分配给自己的那一份 HTML 表单。独立作答，不查看分类器预测、此前分数或他人答案。仅根据显示的回复，判断作者对交谈对象的态度，无需搜索上下文。

1. **友善（Friendly）** 包括对交谈对象表示认可、感谢、关心或支持。
2. **中性（Neutral）** 包括陈述事实、正常反驳，或对交谈对象没有明显褒贬。批评第三人也可能属于中性。
3. **敌意（Hostile）** 包括针对交谈对象的辱骂、威胁、嘲讽或蔑视。引用他人的辱骂不一定代表作者认同。
4. **不明确（Unclear）** 适用于缺乏上下文、信号相互冲突或希望跳过的情况。

按数字键 1–4 或点按钮作答，用 Previous 返回修改。浏览器支持本地存储时会自动保存进度，建议保持文件位置不变。全部作答后下载 JSON 文件，内含批次、读者编号和标签，不含评论正文。

## 给组织者

由三位不同的英语读者各自填写一份，不向他们展示实验结果。表单编号能检查遗漏和重复，无法证明参与者确实是独立的人类。只有取得三份真实、独立完成的答卷后才能评分。

使用[研究环境](README-zh_CN.md)，另装 DuckDB 读取 Parquet 文件。准备步骤会将固定版本的数据下载到本地，表单输出目录须为新目录。

```sh
"$py" -m pip install duckdb==2.0.1
"$py" -m research.blind "$work/data" --prepare "$work/forms"
"$py" -m research.blind "$work/data" --score answers-A.json answers-B.json answers-C.json > "$work/blind-results.json"
```

只有最后一条命令需要回收的答卷。至少两人选择同一明确类别时才确定标签。其余样本从主指标排除并报告数量。单独报告三人一致的明确标签子集、包含不明确选项的两两一致率、各类数量、混淆矩阵和固定[单文件对照](../benchmarks/contrasts.py)的宏平均 F1。不得把分歧自动归入中性，也不使用这批数据选模型。

## 抽样方式

[Google 的 Civil Comments 语料](https://www.tensorflow.org/datasets/catalog/civil_comments) · [固定版本的验证集](https://huggingface.co/datasets/google/civil_comments/tree/f2970eb3a55777454c94069077cc8d9b5866312d/data) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)。程序只读取正文，不用原来的毒性标签。97,320 条评论中，规范化去重后有 10,953 条符合筛选条件，长度为 5–40 词且包含独立的 `you` 或 `your`。过滤器还会剔除控制字符、@ 符号、常用网址前缀和连续五位数字，无法保证完全匿名。另排除 4 条与早期材料重合的文本。加上 `--verify-overlap` 可用包括 UCC 在内的旧语料重新核验交集。将 `civil-tone-1:` 和规范化文本拼接，按 SHA-256 排序取前 150 条。每份表单题目相同、顺序不同。

抽样偏向明确使用第二人称的短回复，无法代表所有评论的类别比例。合成词序实验和早期二分类结果都不算本批次的人工作答。
