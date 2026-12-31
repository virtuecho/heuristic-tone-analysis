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
