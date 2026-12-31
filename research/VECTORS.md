# Can a second score improve a 1 KB classifier?

English | [简体中文](VECTORS-zh_CN.md) · [Project home](../README.md)

## Comparison fixed before scoring

The [runner](vectors.py) uses only the original 6,157 IAC training replies and the [five discussion folds](FRONTIER-PLAN.md). For fold i, score group i, select on (i+1) mod 5 and fit on the other three. A preliminary fit/search pilot and the previous studies used this domain, so the comparison is exploratory. The original development, historical test and reader-study sets are outside this comparison.

The primary comparison is joint two-axis versus scalar quantization at 1,024 bytes. Also report 4,096 bytes and unbounded float controls. Both caps count the complete UTF-8 program including the public interface. Inner macro-F1 selects the program, then fewer bytes and lexical source order break ties. Rebuild each selected recipe and compare every emitted prediction with integer batch inference in isolated Python. Pool outer predictions before computing macro-F1 and accuracy. Report 2,000 paired discussion resamples for preselected differences, also on replies with at most ten whitespace-separated words. These descriptive intervals exclude refitting and multiple-comparison adjustments.

- Refit the settings from round 345,618, including both tables, and recalibrate its cuts on each inner split. This is a control for the earlier recipe, not a new test of the published file.
- Fit ridge on overlapping byte trigrams (375, 509, 1,021 or 2,039 buckets, α 2048) or on trimmed words, three- or four-character prefixes, or words plus adjacent pairs (4,096 or 65,536 buckets, α 256). Use inverse class frequency and downweight counts beyond 100 per reply. For word maps require fitting support of at least 0.1% and less than 100%. Rank by absolute direction coefficient times document frequency to the power 0.35. Keep 48, 80, 112, 144, 256 or 768 IDs.
- Compare a scalar code, separate four-level axes, a joint 16-entry table and a joint table using two extra fitting targets. Every index costs four bits. Direction is F−H and evidence is F+H−2N for one-hot labels F, N, H. Multiply evidence by 0.5. For the last variant, add the standardized IAC agreement and attack ratings multiplied by 0.5 during clustering only. The exported table retains direction and evidence.
- Compare raw sums and 16 times each sum divided by word count plus 1 or 24, rounding down for integers. Search 21 empirical direction quantiles plus zero. For each shift, try every distinct observed value of the absolute shifted direction plus evidence as the neutral boundary. Keep ties together.
- Float controls use every eligible coordinate without quantization, with the same maps and length settings. They are analytic references without a source-size claim.

## Results on 6,157 replies from 1,127 discussions

The 1,024-byte joint table improved macro-F1 over the scalar by 0.0090. The paired 95% interval [−0.0035, +0.0212] spans zero. Increasing the cap to 4,096 bytes changed joint macro-F1 by −0.0055 [−0.0138, +0.0026]. Three of five folds kept the same file. This grid provides little evidence that file size alone explains the errors.

| Method | Largest file (B) | Macro-F1 | Accuracy | Short F1 | Short hostile found / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| release-refit | 923 | 0.4332 | 49.76% | 0.3622 | 34 | 174 |
| line-1024 | 887 | 0.4390 | 50.50% | 0.3548 | 9 | 38 |
| grid-1024 | 926 | 0.4439 | 51.11% | 0.3617 | 10 | 43 |
| pair-1024 | 858 | 0.4480 | 51.16% | 0.3783 | 7 | 31 |
| multi-1024 | 981 | 0.4342 | 49.37% | 0.3738 | 15 | 65 |
| line-4096 | 3399 | 0.4352 | 50.06% | 0.3538 | 11 | 49 |
| grid-4096 | 1225 | 0.4433 | 51.16% | 0.3599 | 11 | 51 |
| pair-4096 | 3438 | 0.4425 | 51.34% | 0.3904 | 13 | 54 |
| multi-4096 | 3292 | 0.4399 | 50.64% | 0.3735 | 14 | 74 |
| float-line | — | 0.4312 | 49.05% | 0.3478 | 14 | 69 |
| float-pair | — | 0.4365 | 49.81% | 0.3604 | 10 | 42 |

On 797 short replies, the joint table produced only 31 false alarms but also missed 83 of 90 hostile replies. The refit caught 34 at the cost of 174 false alarms. Adding the two survey columns to clustering lowered overall macro-F1 by 0.0138 relative to the joint table. There is no demonstrated gain from the extra supervision here.

The [aggregate record](results/vectors.json) includes fold sizes, maps, thresholds, paired intervals, confusion matrices in friendly, neutral, hostile order, and a digest of the predictions. Each method selects its own map. The comparison includes feature selection as well as coding.

## Reproduce after local setup

```sh
.tone/env/bin/python -m research.vectors
```

```powershell
.\.tone\env\Scripts\python.exe -m research.vectors
```

## Follow-up plan · keeping the two original tables

The 24 word IDs in the published fit gave a nonzero second word score for only 11 of the 158 short search replies in a pilot. Test an alternative using features available even when a reply hits no word ID. This follow-up reuses the same discussions after seeing the first results and a fit/search pilot.

Refit the round 345,618 recipe on each fold. Preserve its direction score and global boundaries. Learn local direction and evidence adjustments from the **fit** label counts for each state of one or two binary observations. Try presence of a question mark, exclamation point, double quote, comma, line break, digit or colon, final period, uppercase initial, and length at most 10 or 32 words. For each state and class, take the log ratio of observed to independence-expected counts after adding 10 to both. Half the friendly minus hostile log ratio shifts direction. The average of those two log ratios minus the neutral log ratio adjusts evidence. With evidence alone, the center stays fixed. With direction alone, the width stays fixed.

Select on inner macro-F1 at 1,024 bytes among the refit and adjustments with scale 4, 8, 16, 32, 64 or 128, rejecting reversed or collapsed boundaries. Compare direction only, evidence only and both. Use the previous verification, pooling and resampling procedure. Compare both against the unadjusted refit first. Separately report the same fixed procedure on the repeatedly used local development split for release review.

## Results with conditional decisions

All scores below are pooled macro-F1 over 6,157 replies. The first row follows the fixed plan. The next two are follow-ups chosen after inspecting results. Each cell represents a separate fitting and selection procedure under the full 1,024-byte cap.

| Study | Refit | Direction only | Width only | Shared features | Separate features |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Style](results/style.json) | 0.4332 | 0.4371 | 0.4378 | 0.4346 | — |
| [Byte and word contributions](results/channels.json) | 0.4332 | 0.4298 | 0.4323 | 0.4322 | — |
| [Round 677,954 settings](results/separate.json) | 0.4332 | 0.4365 | 0.4384 | 0.4363 | 0.4399 |

For the planned comparison, using the same features for both adjustments changed macro-F1 by +0.0014 [−0.0058, +0.0086]. On the local 2,064-reply validation split the refit scored 0.4861. Direction alone scored 0.4876, width alone 0.4837 and the shared features 0.4867. The 931-byte joint vector model selected on the same local search split scored 0.4477 on validation and caught just 1 of the 35 hostile short replies.

The second study required at least one binary observation of the learned contributions. It tested the word sum's sign or presence, whether word and byte sums agreed or opposed each other, and whether the word sum dominated. The shared adjustment reached 0.3794 on short replies but lost 0.0010 overall. A fallback may retain the original model.

In the third study we replayed a grid picked during local training. Counts receive 18 extra observations for smoothing. The available scales are 61, 70, 107, 16, 109 and 84. First select a direction adjustment. Then fit the band width using one or two **different** features, keeping the first stage if the second fails to improve the search ranking. The five folds independently selected their features and retained both stages. File sizes ranged from 989 to 1,018 bytes.

Against the refit, the two-stage result changed macro-F1 by +0.0067 [−0.0013, +0.0145]. Against the direction stage it changed macro-F1 by +0.0034 [−0.0033, +0.0101]. The short-reply score was 0.3759. These estimates include model selection within folds but cannot undo earlier reuse of the data. The [release record](HISTORY.md) explains the much smaller impact of the second stage on the local split.

## Reselection with the scores interface

The table above preserves the original label-only API and full CLI. The round 677,954 release added 33 bytes for `scores=True`. The [replay](results/scores.json) charges those bytes before selection. All five folds retained two stages, with files of 1,019, 1,019, 1,022, 1,022 and 1,024 bytes. Two folds changed the width features and another changed only the scale.

Pooled macro-F1 was **0.4412**, accuracy **50.87%** and short-reply macro-F1 0.3787. The difference was +0.0081 [−0.0002, +0.0163] against the refit and +0.0048 [−0.0021, +0.0115] against the direction stage. Reselection explains the change in performance. Reading scores from a fixed model leaves its predictions unchanged.

## Direct comparison of the release settings

The [paired replay](results/releases.json) keeps the discussion groups fixed. Round 685,742 used smoothing 17 and scales 123, 28, 69, 86, 116 and 80. Round 677,954 keeps its original settings. Each fold relearns weights, features and boundaries. This compares procedures on reused data and cannot independently validate the selected files.

The new grid scored 0.4406 macro-F1 against 0.4412 for the old grid. The paired 95% interval for the difference of −0.00061 was [−0.00649, +0.00496]. Short-reply macro-F1 fell from 0.3787 to 0.3715. One fold selected the direction-only fallback on the new grid. Four retained both stages. Both published files support the scores interface.

Each command below prints an aggregate report to standard output and leaves training checkpoints alone. The script accepts `--workers 1` to reduce memory use.

```sh
.tone/env/bin/python -m research.vectors --style
.tone/env/bin/python -m research.vectors --channels
.tone/env/bin/python -m research.vectors --separate
.tone/env/bin/python -m research.vectors --scores
.tone/env/bin/python -m research.vectors --releases
```

```powershell
.\.tone\env\Scripts\python.exe -m research.vectors --style
.\.tone\env\Scripts\python.exe -m research.vectors --channels
.\.tone\env\Scripts\python.exe -m research.vectors --separate
.\.tone\env\Scripts\python.exe -m research.vectors --scores
.\.tone\env\Scripts\python.exe -m research.vectors --releases
```

## Planned check of joint selection

The direction-first procedure can discard a direction before trying any width. One fold above reverted to a single adjustment. To test this, keep both published grids fixed. For each grid, compare its existing two-stage search with all disjoint pairs of one or two style tests per coordinate. Keep only nonconstant direction corrections and nonconstant, nonnegative half-widths. Count the scores interface and the empty-input guard if needed. Preserve the original weight fit, thresholds before adjustment, discussion splits, ranking and 1,024-byte cap.

The primary comparison is the paired change in pooled macro-F1 for the round 685,742 grid. Repeat with round 677,954 as a sensitivity check. Report short replies, hostile detections and false alarms separately. These are exploratory comparisons on reused discussions. Evaluate the two grids as defined, without choosing a scale or model on the outer folds.

## Follow-up plan for intermediate ratings

Of 4,837 local fitting ratings, 1,044 lie within 0.25 of either cutoff, excluding the endpoints. Keep evaluation labels and class-balancing weights fixed. For fitting only, assign friendly mass `clip((r-0.75)/0.5, 0, 1)`, hostile mass by the same rule for −r and the remainder to neutral. This averages the hard decision over a uniform cutoff between 0.75 and 1.25. These are constructed targets, not individual reader votes.

Compare four fits on the same five folds with the round 685,742 grid. Use the original hard targets, use the fractional friendly minus hostile target for both ridge tables, use fractional counts only in the style fit, or use both changes together. The primary comparison is both changes against the hard fit. Selection still uses the same inner macro-F1 and the same full file budget. Do not use the original test partition or independent reader labels.
