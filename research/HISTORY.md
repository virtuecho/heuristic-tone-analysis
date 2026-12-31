# Research summary

English | [简体中文](HISTORY-zh_CN.md) · [Home](../README.md) · [Training](../TRAINING.md) · [Two-axis studies](VECTORS.md)

## What the 1,024 bytes contain

We measure the complete UTF-8 [source](../src/tone.py), including numeric weights, decoders, `predict(text)`, CLI and training dispatch. The 1,024-byte cap excludes Python, its standard library, the trainer, data and checkpoints. The program uses two ridge fits and a small table of conditional adjustments. No hand-picked sentiment vocabulary enters this fit.

1. Lowercase the stripped reply and encode it as UTF-8. For each overlapping three-byte window `a,b,c`, add the weight at `(961*a+31*b+c)%375` to B. Of 375 four-bit weights, 216 are nonzero. The fit uses α = 3579.93415.
2. Split the lowercase reply on whitespace. Trim selected punctuation from both ends of each word. Sum signed eight-bit weights for the low 16 bits of CRC32 over each word's UTF-8 bytes. The fit uses α = 42.56561 and retains the 24 largest absolute coefficients. Other IDs contribute zero to M. Both maps count repeats and allow collisions.
3. With L words, take `S = 16*(4*B+M)//(1+L)`. Round 345,618 used fixed cutoffs on S. Direction is `D = 2*S + offset`. The learned offset is 46 for neither mark, 6 for an exclamation mark alone, 78 for a digit alone, and 22 for both.
4. Use half-width W = 90 when the first non-space character is uppercase and 80 otherwise. Return neutral if `abs(D) <= W`, friendly above the band and hostile below. This second coordinate adjusts the neutral decision. It cannot measure friendliness and hostility simultaneously or estimate confidence.

For “sounds good.”, B = 1, M = 0, S = 21 and D = 88. Capitalizing the first letter changes only W, enough to flip the output. “Thank you!” has B = −10 and M = 0. Its D = −422 is far outside either width. This illustrates why changing thresholds alone cannot repair all errors.

These are diagnostic examples, all with W = 90. “I hope you fail.” scores −314 and is correctly flagged hostile. “You're not an idiot.” scores −858 and “I sincerely appreciate your kindness.” scores −338. Both are also flagged hostile. A larger absolute score does not imply a more reliable judgment.

## What improved on the local split

The original IAC FourForums [rating protocol](PROTOCOL.md) uses the mean nice–nasty rating. Values at least +1 map to friendly, at most −1 to hostile, and the middle to neutral. Readers originally saw context unavailable to the model. These bands approximate interpersonal tone. Macro-F1 gives each class equal weight. Accuracy counts correct messages.

| Local checkpoint round | File bytes | Macro-F1 | Accuracy | Hostile found / 276 | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,713 | 883 | 0.4633 | 51.3% | 88 | 179 |
| 25,789 | 977 | 0.4728 | 51.4% | 113 | 250 |
| 130,196 | 693 | 0.4736 | 51.6% | 100 | 209 |
| 345,618 | 902 | 0.4861 | 52.37% | 105 | 184 |
| 677,954 | 1,024 | 0.4933 | 53.15% | 108 | 183 |
| 685,742 | 1,024 | 0.4939 | 53.25% | 108 | 184 |

The table uses 2,064 validation replies from 348 discussions. At round 775,427 the checkpoint still held the round 685,742 winner, with search macro-F1 of 0.49348 and 89,685 rounds since improvement. A fresh run retries those settings at round 14.

**Only the width changed.** When the first non-space character is not uppercase the half-width fell from 82 to 80. All 2,064 direction scores stayed fixed. The width changed for 128 replies. D is always even, so only ±82 can change the decision. All three affected replies were labeled friendly. Two moved from neutral to friendly and one from neutral to hostile. Over 2,000 paired resamples of discussions, the macro-F1 difference was +0.00055 with a 95% interval of [−0.00024, +0.00168]. This omits uncertainty from repeated selection.

In a separate boundary check, both `please` and `Please` scored −82. Lowercase `please` flipped from neutral to hostile while `Please` stayed neutral. This example is outside the validation counts above.

| Validation slice | Replies | F1 at 677,954 | F1 at 685,742 | Hostile found | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Up to 10 words | 249 | 0.4509 | 0.4509 | 17 → 17 | 53 → 53 |
| Longer replies | 1,815 | 0.5005 | 0.5011 | 91 → 91 | 130 → 131 |

Only 6 of 36 [diagnostic pairs](contrasts.tsv) were both correct, unchanged. The [five-fold comparison](VECTORS.md) estimates search procedures using other splits. A larger byte limit by itself did not consistently raise performance. Independent evidence about unseen domains remains limited.

## Why threshold changes have limits

Round 685,742 made 965 errors on these 2,064 replies. The [read-only comparison](../TRAINING.md) partitions them into three disjoint groups.

| Observation | Replies | Report field |
| --- | ---: | --- |
| The reply was friendly or hostile but direction had the wrong sign or was zero. No width can correct it. | 291 | `wrong_direction` |
| Direction had the right sign but fell inside the neutral band. | 275 | `nonneutral_inside` |
| A neutral reply fell outside the band. | 399 | `neutral_outside` |

There were only **420 distinct (D, W) pairs** on validation. Of these, 232 occurred with several different labels. Any deterministic rule reading only the pair must give the same answer to every reply in a group. Even picking each group's most frequent true label in hindsight gives at most 1,318 correct replies, leaving **at least 746 errors**. This bound overlaps the breakdown above.

The 63.86% ceiling applies only to these replies with both scores fixed. It uses the true labels, so it cannot serve as a measured predictor score or a limit on other 1,024-byte models. A useful next experiment is to preserve more information before rounding and addition, for example by feeding the word and byte contributions separately into the direction and width decisions.

## Earlier work and what it measured

| Question | Main finding | Record |
| --- | --- | --- |
| Can a few rules work? | The first test had only 18 examples. Later attack and politeness scores measure binary proxy tasks. | [Original experiments](../EXPERIMENTS.md) · [Proxy counts](results/proxies.json) |
| How did rules compare with statistical models? | The 997-byte rules found only 9 of 199 hostile replies on 1,677 held-out examples. A 631-byte word model found 52. Those scores belong to archived programs. | [Frozen comparison](README.md) |
| Did it transfer? | On news comments the word model's hostile F1 was 0.146. Controlled word-order pairs showed a narrow benefit from position. | [Transfer](TRANSFER.md) · [Position](POSITION.md) |
| Do more search rounds suffice? | Sparse word weights beat dense ridge on grouped folds. Higher inner search scores often failed to carry over. Combined byte and word scores motivated the previous release. | [Search and length studies](FRONTIER.md) |
| Can we validate the three classes directly? | A sample of 150 messages awaits independent reader labels. No result is claimed. | [Reader study](BLIND.md) |

## Reproduce with the training environment

Run these focused checks after [setup](../TRAINING.md) to refit the release, verify the byte and word tables, and check predictions and intervals without a private checkpoint.

```sh
.tone/env/bin/python -m unittest tests.test_trainer tests.test_vectors tests.test_results
```

```powershell
.\.tone\env\Scripts\python.exe -m unittest tests.test_trainer tests.test_vectors tests.test_results
```
