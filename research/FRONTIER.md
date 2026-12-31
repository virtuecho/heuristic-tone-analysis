# Which search methods transfer to other discussions?

English | [简体中文](FRONTIER-zh_CN.md) · [Project home](../README.md) · [Plan](FRONTIER-PLAN.md) · [Data](results/frontier.json)

**A small table of selected word IDs scored 0.4360 macro-F1** on 6,157 replies from 1,127 discussions. Its advantage over dense ridge was 0.0229, with a paired 95% interval of [0.0080, 0.0385]. It still missed 558 of 745 hostile replies and flagged 474 others incorrectly. More search did not reliably improve the result. The population with the highest mean search score (0.4758) scored 0.4195 on other discussions.

## What was compared

We used only the original IAC training partition. Five folds each used three groups for fitting, one for selection and the remaining group for scoring. All replies from one discussion stay together. Each reply received one out-of-fold prediction per feasible comparison. We pooled confusion counts, then averaged F1 across the three [attitude bands](PROTOCOL.md). Each class counts equally. The search column instead averages five inner scores without weighting.

These results measure **search procedures**. The earlier 693-byte predictor used a different fitting and selection schedule. Its 0.4736 validation score on another split cannot be ranked against this table. The original IAC test, UCC and reader study were excluded. Prior development used this domain and a pilot used the training partition, so these comparisons remain exploratory.

- `indexed` fits ridge on 16-bit word IDs. It stores only the largest absolute coefficients as signed bytes plus the IDs. A word can share its ID with another word. The model has no order information beyond token boundaries. A punctuation-trimmed variant competes with raw words. No tone words were supplied.
- `word` and `char` restrict dense ridge to word or character maps. `linear` selects across both. `char8` restricts character weights to eight bits. The two hashed classifiers fit three classes with Naive Bayes or logistic regression.
- `random` and `evolved` each tested 768 distinct eligible formulas per fold across eight matched maps (96 per map). The latter reused high-scoring subexpressions.
- `original`, `diverse` and `expanded` each ran 96 rounds with 9,216 formula evaluations per fold. The second protected six top parents and reserved places for other feature families. The third also introduced indexed words. Selection used only the inner search group. The small fixed `indexed` grid skipped formula evolution entirely.
- Archived `tone`, `micro`, `nano`, lexicons and the unbounded `reference` used no IAC fit. They keep their original interfaces. The majority label was learned from each fitting group.

## Full program at 1,024 bytes

The byte range spans the five selected programs. Fixed controls show actual bytes. Constant decisions have no measured source size. `reference` exceeds the budget.

| Method | Selected bytes | Mean search | Pooled macro-F1 | Accuracy | Friendly F1 | Neutral F1 | Hostile F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| indexed | 571–985 | 0.4535 | 0.4360 | 49.7% | 0.5853 | 0.4566 | 0.2660 |
| word | 405–673 | 0.4398 | 0.4095 | 47.4% | 0.5798 | 0.4069 | 0.2419 |
| linear | 400–1004 | 0.4531 | 0.4130 | 47.3% | 0.5789 | 0.4175 | 0.2427 |
| char | 400–1004 | 0.4531 | 0.4130 | 47.3% | 0.5789 | 0.4175 | 0.2427 |
| char8 | 373–1004 | 0.4527 | 0.4094 | 47.4% | 0.5778 | 0.4232 | 0.2272 |
| hashed-nb | 731–986 | 0.4092 | 0.4011 | 47.9% | 0.5977 | 0.3997 | 0.2058 |
| hashed-logistic | 547–1005 | 0.4144 | 0.3936 | 45.2% | 0.5565 | 0.4063 | 0.2179 |
| random | 447–951 | 0.4529 | 0.4155 | 47.4% | 0.5807 | 0.4236 | 0.2423 |
| evolved | 470–922 | 0.4540 | 0.4208 | 47.6% | 0.5748 | 0.4354 | 0.2522 |
| original | 534–891 | 0.4661 | 0.4097 | 48.8% | 0.5911 | 0.4449 | 0.1930 |
| diverse | 575–1020 | 0.4652 | 0.4097 | 46.8% | 0.5680 | 0.4279 | 0.2332 |
| expanded | 602–910 | 0.4758 | 0.4195 | 48.5% | 0.5923 | 0.4256 | 0.2407 |
| train-majority | — | — | 0.2228 | 50.2% | 0.6683 | 0.0000 | 0.0000 |
| always-neutral | — | — | 0.1826 | 37.7% | 0.0000 | 0.5477 | 0.0000 |
| tone | 997 | — | 0.3006 | 40.8% | 0.2762 | 0.5204 | 0.1053 |
| micro | 364 | — | 0.2682 | 39.8% | 0.1981 | 0.5320 | 0.0746 |
| nano | 154 | — | 0.2225 | 38.4% | 0.1000 | 0.5394 | 0.0281 |
| lexicon-154 | 154 | — | 0.2718 | 38.9% | 0.1609 | 0.5315 | 0.1230 |
| lexicon-364 | 360 | — | 0.2527 | 38.6% | 0.1155 | 0.5352 | 0.1075 |
| lexicon-997 | 888 | — | 0.2452 | 38.6% | 0.1437 | 0.5318 | 0.0600 |
| reference | 9705 | — | 0.2619 | 39.4% | 0.1676 | 0.5353 | 0.0829 |

### Uncertainty

We resampled whole discussions jointly 2,000 times. The intervals condition on the fitted predictors and do not adjust for multiple comparisons. The experiment provides no estimate of the contribution of AI assistance. The difference between a learned model and a fixed control also includes access to training labels.

| Paired difference | Δ macro-F1 | 95% interval |
| --- | ---: | ---: |
| char - char8 | +0.00366 | [-0.0033, +0.0101] |
| diverse - original | +0.00004 | [-0.0144, +0.0146] |
| evolved - random | +0.00526 | [-0.0050, +0.0164] |
| expanded - diverse | +0.00982 | [-0.0065, +0.0249] |
| expanded - original | +0.00985 | [-0.0071, +0.0269] |
| expanded - tone | +0.11890 | [+0.1000, +0.1369] |
| hashed-logistic - tone | +0.09296 | [+0.0754, +0.1108] |
| indexed - linear | +0.02292 | [+0.0080, +0.0385] |
| indexed - word | +0.02644 | [+0.0104, +0.0415] |
| indexed - tone | +0.13535 | [+0.1163, +0.1539] |
| linear - tone | +0.11244 | [+0.0934, +0.1311] |
| original - tone | +0.10905 | [+0.0918, +0.1269] |

## Scores by source budget

Each cell gives pooled out-of-fold macro-F1 for the highest inner score within that ceiling. A dash means at least one fold had no fitting program. The CLI includes imports, weights, decoder, final newline, `predict(text)` and the training entry point. All emitted winners ran in isolated standard-library Python and reproduced their inner score.

| Method | 128 | 154 | 256 | 364 | 512 | 997 | 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| indexed | — | — | — | — | 0.4192 | 0.4360 | 0.4360 |
| word | — | — | — | 0.4102 | 0.4042 | 0.4095 | 0.4095 |
| linear | — | — | — | 0.4120 | 0.4050 | 0.4099 | 0.4130 |
| char | — | — | — | 0.4050 | 0.4047 | 0.4099 | 0.4130 |
| char8 | — | — | — | 0.3949 | 0.4076 | 0.4081 | 0.4094 |
| hashed-nb | — | — | — | — | 0.3521 | 0.4011 | 0.4011 |
| hashed-logistic | — | — | — | — | 0.3594 | 0.3903 | 0.3936 |
| random | — | — | — | 0.4121 | 0.4265 | 0.4155 | 0.4155 |
| evolved | — | — | — | 0.4121 | 0.4250 | 0.4208 | 0.4208 |
| original | — | — | — | 0.4127 | 0.4097 | 0.4097 | 0.4097 |
| diverse | — | — | — | 0.4036 | 0.4086 | 0.4076 | 0.4097 |
| expanded | — | — | — | 0.4095 | 0.4218 | 0.4195 | 0.4195 |

### Importable function alone

Omitting the CLI saves 165 bytes. This table measures the same searches with that interface cost removed. It creates no extra distributed model.

| Method | 128 | 154 | 256 | 364 | 512 | 997 | 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| indexed | — | — | — | 0.4216 | 0.4305 | 0.4360 | 0.4360 |
| word | — | 0.3721 | 0.4145 | 0.4042 | 0.4095 | 0.4095 | 0.4095 |
| linear | — | 0.3894 | 0.4056 | 0.4070 | 0.4084 | 0.4130 | 0.4130 |
| char | — | 0.3894 | 0.4053 | 0.4067 | 0.4081 | 0.4130 | 0.4130 |
| char8 | — | — | 0.4200 | 0.4067 | 0.4081 | 0.4094 | 0.4094 |
| hashed-nb | — | — | 0.3077 | 0.3521 | 0.3737 | 0.3956 | 0.3956 |
| hashed-logistic | — | — | 0.3475 | 0.3594 | 0.3804 | 0.3935 | 0.3935 |
| random | — | — | 0.4201 | 0.4262 | 0.4216 | 0.4155 | 0.4155 |
| evolved | — | — | 0.4201 | 0.4250 | 0.4137 | 0.4208 | 0.4208 |
| original | — | 0.3921 | 0.4204 | 0.4080 | 0.4057 | 0.4097 | 0.4097 |
| diverse | — | 0.3923 | 0.4115 | 0.4095 | 0.4035 | 0.4097 | 0.4097 |
| expanded | — | 0.3868 | 0.4175 | 0.4179 | 0.4192 | 0.4293 | 0.4293 |

### Selection frontiers

The [aggregate report](results/frontier.json) stores every observed non-dominated pair of bytes and inner macro-F1 in `folds[].search_frontiers`, grouped by interface and method. For example, in fold 0 the CLI for `indexed` rose from 0.4380 at 512 bytes to 0.4558 at 571 bytes. The other four folds chose 972, 649, 845 and 985 bytes at the largest ceiling. Larger budgets can lower out-of-fold performance. The JSON also contains all confusion matrices, per-class F1, intervals and a digest of aligned predictions. Rows are actual labels and columns are predictions in friendly, neutral, hostile order.

## Reproduction

The comparison was specified in `74b33af` and run at `e261a17` after fixing the evaluation harness for functions without a CLI. The [runner](frontier.py) prints JSON and writes no models or checkpoints. After [training setup](../README.md), run from the repository root. Use `--workers 1` for a serial run. The default uses at most five processes. Floating-point fits can vary across platforms.

**macOS / Linux**

```sh
.tone/env/bin/python -m research.frontier
```

**Windows (PowerShell)**

```powershell
.\.tone\env\Scripts\python.exe -m research.frontier
```

## Can one score use both features?

In a [follow-up](combined.py) at `8fd378b`, we kept the five discussion folds and changed the candidate grid. Both tables fit in one function. It multiplies the 4-bit byte-trigram sum by a learned integer from 1, 2, 4 and 8, then adds up to 64 weighted word IDs. The independent fit trains both tables against the original targets. The residual fit trains the word table on what the unquantized byte score misses. Each procedure can select raw or length-adjusted scores. The [plan](FRONTIER-PLAN.md) and [fold records](results/combined.json) give the full settings.

| Procedure | Bytes | Macro-F1 | ≤10 words | >10 words | Hostile found / 745 | False alarms | 95% interval for difference from bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bytes | 628–654 | 0.4256 | 0.3451 | 0.4339 | 175 | 528 | — |
| Words | 666–951 | 0.4282 | 0.3314 | 0.4370 | 193 | 569 | [−0.0119, +0.0165] |
| Independent | 854–991 | 0.4394 | 0.3500 | 0.4468 | 192 | 525 | [+0.0023, +0.0259] |
| Residual | 913–991 | 0.4414 | 0.3548 | 0.4498 | 211 | 554 | [+0.0040, +0.0279] |

Most of the evidence comes from the 5,360 longer replies. On 797 short replies the residual difference was +0.0097 with interval [−0.0211, +0.0397]. It found only 10 of 90 hostile short replies. Both word-assisted procedures deserve a place in the search. This comparison does not establish which of the two is better.

**Separate checkpoint split.** Selecting once on 1,320 search replies after fitting on 4,837 gave an 854-byte residual program. It dropped from 0.5136 on search to 0.4329 on the 2,064 validation replies. Validation scores were 0.4337 for bytes, 0.4319 for words and 0.4446 for the independent fit. The checkpoint at that time scored 0.4736 after repeated validation-based selection. The new procedures have different selection histories and this comparison did not replace the release.

To reproduce the grouped follow-up, use the same environment as above.

```sh
.tone/env/bin/python -m research.combined
```

```powershell
.\.tone\env\Scripts\python.exe -m research.combined
```

## Short replies and length adjustment

The [length study](length.py) reused the same folds. Multiply fitting weights for replies of at most ten words by the stated factor and normalize the multipliers to mean one. After the original residual selection in each fold, hold both tables fixed. Compare the standard score with `16*S // (L+k)` for three offsets k, where S is the combined sum and L the word count. Refit only the two cuts on the search group.

| Factor | Offset | Max bytes | All F1 | Short F1 | Long F1 | Short hostile / 90 | Hostile / 745 | False alarms | 95% interval for overall difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | standard | 991 | 0.4414 | 0.3548 | 0.4498 | 10 | 211 | 554 | [+0.0000, +0.0000] |
| 1 | 1 | 1013 | 0.4322 | 0.3490 | 0.4455 | 39 | 249 | 725 | [-0.0210, +0.0029] |
| 1 | 8 | 1012 | 0.4358 | 0.3708 | 0.4459 | 28 | 262 | 731 | [-0.0159, +0.0050] |
| 1 | 32 | 1012 | 0.4420 | 0.3503 | 0.4512 | 13 | 251 | 667 | [-0.0100, +0.0106] |
| 4 | standard | 1001 | 0.4262 | 0.3482 | 0.4332 | 10 | 218 | 649 | [-0.0271, -0.0024] |
| 4 | 1 | 1024 | 0.4164 | 0.3388 | 0.4293 | 35 | 238 | 799 | [-0.0403, -0.0098] |
| 4 | 8 | 1023 | 0.4228 | 0.3638 | 0.4322 | 28 | 259 | 810 | [-0.0329, -0.0039] |
| 4 | 32 | 1024 | 0.4292 | 0.3764 | 0.4338 | 17 | 229 | 641 | [-0.0265, +0.0015] |
| 0.5 | standard | 991 | 0.4405 | 0.3750 | 0.4469 | 12 | 220 | 614 | [-0.0101, +0.0085] |
| 0.5 | 1 | 1014 | 0.4322 | 0.3570 | 0.4440 | 42 | 259 | 752 | [-0.0218, +0.0035] |
| 0.5 | 8 | 1013 | 0.4321 | 0.3649 | 0.4424 | 30 | 249 | 711 | [-0.0215, +0.0030] |
| 0.5 | 32 | 1013 | 0.4482 | 0.3894 | 0.4534 | 17 | 245 | 595 | [-0.0052, +0.0185] |

[All results](results/length.json) use three-class macro-F1 and paired discussion intervals against the standard score with factor one. The highest score, 0.4482, was chosen after inspecting twelve settings on reused data. Its interval includes zero and false alarms increased from 554 to 595. Separate cuts for short and long inputs failed to fit the 1,024-byte ceiling across all five folds in the pilot. One in three combined search rounds tries factor 0.5 and offset 32. Reproduce with the following commands.

```sh
.tone/env/bin/python -m research.length
```

```powershell
.\.tone\env\Scripts\python.exe -m research.length
```
