# Frozen transfer check · Hostility in news comments

English | [简体中文](TRANSFER-zh_CN.md)

This plan follows the IAC results. No changes to the models or thresholds in [the development freeze](results/development.json) at `39251c8`. No UCC model predictions or performance estimates have been inspected. The file header, size, row count and field encodings were checked. No UCC training or validation data will be used.

Use [Price et al. (2020)](https://aclanthology.org/2020.alw-1.15/), [Unhealthy Comments Corpus](https://github.com/conversationai/unhealthy-conversations/tree/55934d0079073095af8b69807d235e40c8aceff4), the official `corpus/test.csv` only. These are reader comments from The Globe and Mail. The binary `hostile` label refers to the comment. It need not target the interlocutor. A negative label cannot distinguish neutral from friendly. This is a secondary check of one decision across domains. Do not use the `healthy` label to infer friendliness or report three-class scores.

1. Reuse [IAC normalization](../benchmarks/iac.py). Exclude blank keys and matches with any earlier local, Wikimedia, Stanford or IAC response text, including unused splits. For duplicate UCC comments keep the first in file order. Do not use the labels to choose exclusions.
2. Test all fixed predictors, constants, six IAC ablations and seven compact or unrestricted models fit on IAC, plus both float controls. Verify their development freeze before scoring. Add always-hostile and the original dedicated attack mode as separate binary controls. Count only a hostile prediction as positive for each three-way classifier. No tuning, rebalancing or threshold selection.
3. Report positive-class precision, recall, F1 and the four confusion counts. Primary comparison within this check is Tone against the frozen word ridge model. Also provide descriptive counts on comments marked sarcastic or non-sarcastic and the subset with hostility-label confidence ≥ 0.8. Do not interpret this as sarcasm recognition. No thread identifier is provided here, so no independent-comment uncertainty claim.
4. Evaluate once with a locked program, publish aggregates only, and document overlaps and the [dataset license](https://creativecommons.org/licenses/by-nc-sa/4.0/). A change of domain and a change of labeling both affect this comparison.

The [WAC data analysis](https://aclanthology.org/2020.lrec-1.173.pdf#page=2) reports that the Wikimedia aggression and attack sets use the same comments. We therefore exclude the aggression set as a possible new test.

## Recorded results

The protocol was committed at `c9c7ca3` and the scoring code at `706966a`. Of 4,425 official test comments, 11 matched earlier data and one was a repeated comment. Among 4,413 eligible comments, 108 (2.45%) were labeled hostile. Neither IAC nor UCC test outcomes were used to select the predictors. The comment-level target and class balance differ from those of the IAC evaluation.

[Full counts for 26 methods and four slices](results/transfer.json) include true positives (TP), false positives (FP), false negatives (FN) and true negatives (TN). Unsupported precision or recall is displayed as zero.

| Method | TP | FP | FN | TN | Precision | Recall | Hostile F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always-hostile | 108 | 4305 | 0 | 0 | 0.024 | 1.000 | 0.048 |
| nano | 8 | 26 | 100 | 4279 | 0.235 | 0.074 | 0.113 |
| micro | 9 | 31 | 99 | 4274 | 0.225 | 0.083 | 0.122 |
| tone | 17 | 103 | 91 | 4202 | 0.142 | 0.157 | 0.149 |
| reference-attack | 23 | 171 | 85 | 4134 | 0.119 | 0.213 | 0.152 |
| greedy-154 | 33 | 389 | 75 | 3916 | 0.078 | 0.306 | 0.125 |
| ridge-word | 30 | 272 | 78 | 4033 | 0.099 | 0.278 | 0.146 |
| ridge-char | 25 | 423 | 83 | 3882 | 0.056 | 0.231 | 0.090 |
| word-nb | 12 | 124 | 96 | 4181 | 0.088 | 0.111 | 0.098 |
| char-svm | 35 | 508 | 73 | 3797 | 0.064 | 0.324 | 0.108 |

The IAC-trained word model caught 13 more hostile comments than Tone at the cost of 169 additional false positives. Its 30 correct detections came from 302 flags. The IAC result does not justify switching the default for these comments.

| Slice · Method | TP | FP | FN | TN | Precision | Recall | Hostile F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sarcastic · tone | 3 | 3 | 28 | 167 | 0.500 | 0.097 | 0.162 |
| Sarcastic · ridge-word | 10 | 21 | 21 | 149 | 0.323 | 0.323 | 0.323 |
| Not sarcastic · tone | 14 | 100 | 63 | 4035 | 0.123 | 0.182 | 0.147 |
| Not sarcastic · ridge-word | 20 | 251 | 57 | 3884 | 0.074 | 0.260 | 0.115 |
| Confidence ≥ 0.8 · tone | 5 | 72 | 19 | 3778 | 0.065 | 0.208 | 0.099 |
| Confidence ≥ 0.8 · ridge-word | 7 | 240 | 17 | 3610 | 0.028 | 0.292 | 0.052 |

Among the 201 comments marked sarcastic, 31 also have a hostile label. In the high-confidence slice, only 24 of 3,874 comments are hostile. Confidence describes the annotation. Neither model estimates confidence or predicts sarcasm.

## Reproduction

Use the [study environment](README.md) from the project root. The transfer script refits on IAC training data, verifies development predictions, and reads the official UCC test split. It does not score the IAC test split. Add `--verify-overlap` to the second command if all the optional earlier corpora are present. The script checks [nine cached digests](../benchmarks/ucc_overlap.json).

```sh
"$py" -m research.download "$work/data"
"$py" -m benchmarks.ucc "$work/data"
"$py" -m research.transfer "$work/data" --output "$work/ucc.json"
```
