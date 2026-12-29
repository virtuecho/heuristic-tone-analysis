# Direct three-class annotation

English | [简体中文](BLIND-zh_CN.md) · [Study](README.md)

**Status: awaiting independent readers.** No score from this sample is available. The [manifest](civil.json) fixes a 150-item sample before any predictions. These are real user comments and may contain offensive language or personal details. Keep the forms and returns private. No information is sent by the form.

## For readers

Open only your assigned HTML sheet in a browser. Work alone without looking at classifier predictions, earlier scores or other answers. Judge how the writer treats the person being addressed. Judge the reply as shown, without searching for context.

1. **Friendly** covers appreciation, gratitude, warmth or support directed at that person.
2. **Neutral** covers factual replies, ordinary disagreement or no clear attitude toward the addressee. Criticism of someone else can be neutral here.
3. **Hostile** covers insults, threats, ridicule or contempt directed at that person. Quoting someone else's insult does not automatically endorse it.
4. **Unclear** is for missing context, genuinely mixed signals or any item you wish to skip.

Use keys 1–4 or the buttons. Previous lets you change an answer. The page saves progress in this browser where available. Keep the file in place. After every item has a response, download the JSON file containing the batch, reader ID and labels. It contains no comment text.

## For the coordinator

Use three different English readers, one sheet each. Do not show them the experiment results. The sheet identifiers check completeness and accidental duplication. They cannot establish independent human participation. Only score genuine, independently completed forms.

Run in the [study environment](README.md). DuckDB is an optional reader for Parquet. Preparation downloads the pinned source into a local directory. The output folder must be new.

```sh
"$py" -m pip install duckdb==2.0.1
"$py" -m research.blind "$work/data" --prepare "$work/forms"
"$py" -m research.blind "$work/data" --score answers-A.json answers-B.json answers-C.json > "$work/blind-results.json"
```

Only the last command needs returned files. Two matching substantive votes determine the label. Exclude all other cases from the primary metric and report their count. Separately report unanimous substantive cases, agreement over all reader pairs including unclear votes, class support, confusion matrices and macro-F1 for the frozen [standalone comparisons](../benchmarks/contrasts.py). Never turn disagreement into a neutral label. Avoid using this batch for model selection.

## Sampling

[Google's Civil Comments archive](https://www.tensorflow.org/datasets/catalog/civil_comments) · [pinned validation file](https://huggingface.co/datasets/google/civil_comments/tree/f2970eb3a55777454c94069077cc8d9b5866312d/data) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Read only the text field. Original toxicity labels play no role. Among 97,320 comments, 10,953 distinct normalized replies met the filter for 5–40 words and an explicit `you` or `your`. The filter also rejects control characters, @ signs, common URL prefixes and strings of five consecutive digits. This is not full anonymization. Four normalized matches with earlier material were removed. `--verify-overlap` checks this against the previous corpora, including UCC. Select the first 150 keys ordered by SHA-256 of `civil-tone-1:` followed by the normalized text. Each sheet orders the same comments differently.

The sample favors explicit second-person language. It cannot estimate prevalence across all comments. Neither the synthetic word-order task nor earlier binary results count as human decisions here.
