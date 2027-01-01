# Research summary

English | [简体中文](HISTORY-zh_CN.md) · [Home](../README.md) · [Training](../TRAINING.md) · [Two-axis studies](VECTORS.md) · [Token studies](OBSERVATIONS.md)

## What the 971 bytes contain

We measure the complete UTF-8 [source](../src/tone.py), including numeric weights, decoders, `predict(text)`, CLI and training dispatch. The 1,024-byte cap excludes Python, its standard library, the trainer, data and checkpoints. The program uses two ridge fits and a small table of conditional adjustments. No hand-picked sentiment vocabulary enters this fit.

1. Lowercase the stripped reply and encode it as UTF-8. For each overlapping three-byte window `a,b,c`, add the weight at `(961*a+31*b+c)%375` to B. Of 375 four-bit weights, 216 are nonzero. The fit uses α = 3579.93415.
2. Split the lowercase reply on whitespace. Trim selected punctuation from both ends of each word. Sum signed eight-bit weights for the low 16 bits of CRC32 over each word's UTF-8 bytes. The fit uses α = 42.56561 and retains the 24 largest absolute coefficients. Other IDs contribute zero to M. Both maps count repeats and allow collisions.
3. With L words, take `S = 16*(4*B+M)//max(5,1+L)`. Round 345,618 used fixed cutoffs on S. Direction is `D = 2*S + offset`. The learned offset is 46 for neither mark, 6 for an exclamation mark alone, 78 for a digit alone, and 22 for both.
4. Use half-width W = 90 when the first non-space character is uppercase and 80 otherwise. Return neutral if `abs(D) <= W`, friendly above the band and hostile below. This second coordinate adjusts the neutral decision. It cannot measure friendliness and hostility simultaneously or estimate confidence.

For “that seems good to me.”, B = 2, M = 0, S = 21 and D = 88. Capitalizing the first letter changes only W, enough to flip the output. “Thank you!” has B = −10, M = 0 and D = −250, still far outside either width.

These are diagnostic examples, all with W = 90. “I hope you fail.” scores −314 and is correctly flagged hostile. “You're not an idiot.” scores −858 and “I sincerely appreciate your kindness.” scores −338. Both are also flagged hostile. A larger absolute score does not imply a more reliable judgment.

## Why a larger decoded table makes a smaller file

The previous 1,021-byte file packed two four-bit values in each byte before compression. This model has 159 zeros and only a few common nonzero values. Storing one shifted value per byte lets [zlib's Huffman-only strategy](https://zlib.net/manual.html) use short codes for common values. The compressed stream shrank from 140 to 124 bytes. Indexing directly also removes a shift and mask for each byte triple. The tradeoff is a decoded table of 375 bytes in place of 188. These figures exclude Python object overhead.

The [comparison](results/lookup.json) rebuilt both programs from the same numbers. All labels, directions and widths matched on 6,157 training replies, 2,064 validation replies and 189 local examples. On one arm64 Mac with Python 3.13.7 we warmed both programs and timed ten alternating passes each over the training replies. Median batch time divided by reply count fell from 121.4 to 87.2 microseconds (28.2%). This excludes import, fitting and disk access. Other machines can differ. The change affects file size and prediction cost only.

Reproduce both exports and the timing after [setup](../TRAINING.md).

```sh
.tone/env/bin/python -m research.lookup
```

```powershell
.\.tone\env\Scripts\python.exe -m research.lookup
```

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
| 775,430\* | 971 | 0.4951 | 53.34% | 108 | 181 |

All rows use the same 2,064 validation replies from 348 discussions. The round 775,427 snapshot still held the round 685,742 model. After three rounds on a copy, the refit raised search macro-F1 from 0.49348 to 0.49442. Round 14 of a fresh run reproduced the same file. The asterisk denotes a round on the copy.

**Only length normalization changed.** Hold both tables, direction adjustments and band widths fixed. The search split selected a minimum denominator of five. Of 39 validation replies under four words, 38 changed direction score and three moved from hostile to neutral. Two were corrected and the third was actually friendly. Over 2,000 paired discussion resamples the macro-F1 difference was +0.00120 with a 95% interval of [0.00000, +0.00283]. This omits uncertainty from repeated selection.

On 77 reused regression examples macro-F1 fell from 0.5307 to 0.5193. In separate checks, lowercase `please` moved from hostile to neutral, but `sounds good.` also moved from friendly to neutral.

| Validation slice | Replies | F1 at 685,742 | F1 at 775,430* | Hostile found | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Up to 10 words | 249 | 0.4509 | 0.4591 | 17 → 17 | 53 → 50 |
| Longer replies | 1,815 | 0.5011 | 0.5011 | 91 → 91 | 131 → 131 |

Only 6 of 36 [diagnostic pairs](contrasts.tsv) were both correct, unchanged. The [five-fold comparison](VECTORS.md) estimates search procedures using other splits. A larger byte limit by itself did not consistently raise performance. Independent evidence about unseen domains remains limited.

## How much does the second score contribute?

Hold every direction fixed and replace all half-widths by the best single value on the search split. On the local checkpoint copy, [review](../TRAINING.md) selected 90 from 1,320 search replies. On the 2,064 reused validation replies the variable band changed six decisions. It corrected four and switched two between wrong labels. There was one extra hostile false alarm. Correct predictions rose from 1,097 to 1,101 and macro F1 from 0.49386 to 0.49507. This compares two decisions on the same scores. The file compression had no effect.

The [grouped comparison](OBSERVATIONS.md) repeated this control on the training partition. It gave 3,142 correct with a variable band versus 3,088 with a fixed one. Macro F1 rose from 0.43845 to 0.44447, a difference of +0.00602 [−0.00168, +0.01356]. These data are compatible with no gain on other discussions. Most extra correct replies were friendly. Hostile hits fell by one.

Separating punctuation improved the vector model relative to trimming punctuation (+0.01511 macro F1) but did not help when mixed with the byte table. The trainer now explores punctuation in vector rounds. Learned word-dependent widths, second-order corrections, logistic fitting and extra calibration remain [research comparisons](OBSERVATIONS.md).

## Why threshold changes have limits

Round 775,430 made 963 errors on these 2,064 replies. The [read-only comparison](../TRAINING.md) partitions them into three disjoint groups.

| Observation | Replies | Report field |
| --- | ---: | --- |
| The reply was friendly or hostile but direction had the wrong sign or was zero. No width can correct it. | 291 | `wrong_direction` |
| Direction had the right sign but fell inside the neutral band. | 275 | `nonneutral_inside` |
| A neutral reply fell outside the band. | 397 | `neutral_outside` |

There were only **414 distinct (D, W) pairs** on validation. Of these, 232 occurred with several different labels. Any deterministic rule reading only the pair must give the same answer to every reply in a group. Even picking each group's most frequent true label in hindsight gives at most 1,312 correct replies, leaving **at least 752 errors**. This bound overlaps the breakdown above.

The 63.57% ceiling applies only to these replies with both scores fixed. It uses the true labels, so it cannot serve as a measured predictor score or a limit on other 1,024-byte models. In a [grouped follow-up](VECTORS.md), directly feeding the word sum into the width calculation lowered macro-F1 from 0.4406 to 0.4310.

## Why keep the current predictor?

We refit each procedure on five discussion splits of 6,157 training replies. This comparison uses different replies from the local validation table above. Of the 797 replies up to ten words, 90 were hostile. The last two columns count short replies only.

| Procedure | Overall macro F1 | Short macro F1 | Detected / 90 | False alarms |
| --- | ---: | ---: | ---: | ---: |
| [Previous release](results/floors.json) | 0.4406 | 0.3715 | 33 | 178 |
| [Current length floor](results/floors.json) | 0.4445 | 0.3970 | 28 | 138 |
| [Tagged words and pairs](results/states.json) | 0.4516 | 0.3596 | 9 | 41 |
| [Plus question and exclamation marks](results/states.json) | 0.4584 | 0.3468 | 3 | 19 |
| [Plus exclamation, digits and case](results/states.json) | 0.4511 | 0.3750 | 15 | 72 |
| [Plus question mark and length](results/states.json) | 0.4571 | 0.3102 | 2 | 13 |

The three “plus” rows are separate additions to the tagged table. Question and exclamation marks gave the best overall score here. The improvement over the current procedure was +0.01388, with a paired 95% interval of [−0.00397, +0.03012]. That model missed 87 of 90 hostile short replies. The trainer can explore these tables without replacing the published file. [Experiments and commands](VECTORS.md) also cover teacher predictions, short-reply weighting and alternative rounding.

## How much training time did batching save?

On one arm64 Mac with Python 3.13.7, one worker replayed rounds 775,449–775,460 starting from the same copy of the checkpoint at 775,448. Each implementation ran four times in one process, resetting the search state each time. Excluding the first pass, the median for 12 rounds fell from 4.18 s to 2.48 s. This measures the round computations and parent updates, excluding package loading, data loading and checkpoint writes. Performance will vary with CPU, parallelism and proposal mix.

The replay produced identical candidate hashes, scores and search state after excluding timing. A separate two-worker restart from round 775,427 ran 21 rounds through the original command. The two saved files differed only in elapsed time, save time and checksum. [Training](../TRAINING.md) explains the isolated spot checks during search and the full check before replacing a winner.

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
