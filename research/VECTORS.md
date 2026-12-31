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

## Do joint selection or intermediate ratings help?

[Joint selection](results/joint.json) tries one or two distinct style tests per coordinate with no shared tests. Both adjustments must vary, all half-widths must be nonnegative, and the file must fit with the scores interface and any necessary blank-input guard. Sequential selection can fall back to a single adjustment with a label-only interface. Both procedures start with the same weights and cuts.

[Intermediate ratings](results/ratings.json) change only the fitting targets. Of 4,837 local fitting replies, 1,044 have a mean rating within 0.25 of either cutoff, excluding the endpoints. Assign friendly mass `clip((r-0.75)/0.5, 0, 1)`, hostile mass by the same rule for −r and the rest to neutral. These weights approximate uncertainty near a cutoff without estimating individual votes. Ridge fits use friendly minus hostile mass. Style tables use weighted counts. Class balancing and evaluation labels stay fixed.

The five folds use round 685,742 settings and pool 6,157 out-of-fold predictions, including 797 short replies. The rows show the original procedure, joint selection, fractional targets for ridge alone, fractional counts for style alone and both changes together.

| Method | Macro-F1 | Accuracy | Short macro-F1 | Hostile found / 745 | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| r685742-1024 | 0.44063 | 50.59% | 0.37148 | 213 | 595 |
| joint685742-1024 | 0.43995 | 50.84% | 0.36582 | 211 | 603 |
| ridge-1024 | 0.43985 | 49.59% | 0.36643 | 250 | 703 |
| style-1024 | 0.43763 | 50.28% | 0.37092 | 217 | 610 |
| bothsoft-1024 | 0.44086 | 49.75% | 0.35895 | 256 | 720 |

Joint selection changed macro-F1 by −0.00068 [−0.00966, +0.00860]. Repeating it with round 677,954 settings gave a difference of −0.00033. Using fractional targets in both fits changed macro-F1 by +0.00024 [−0.01129, +0.01215], with 43 more hostile replies detected and 125 extra false alarms. Both experiments remain outside default training.

## Does covering more replies with word weights help?

In a fitting and search pilot, ranking IDs by absolute ridge weight times the square root of document frequency increased nonzero word sums from 11 to 79 of 158 short search replies but lowered search macro-F1. Refitting the 24 retained terms also failed to improve the pilot, so we kept the original weights.

The [five-fold replay](results/coverage.json) counts document frequency only in each fitting partition. Rank by absolute coefficient times frequency raised to 0, 0.5 or 0.25. Keep 24 IDs, round 685,742 settings and hard targets. Relearn cuts and conditional adjustments in each fold. Coverage counts nonzero word sums. Hits and false alarms are for hostile predictions on all replies.

| Exponent | Covered / 6,157 | Short covered / 797 | Macro-F1 | Short macro-F1 | Hits | False alarms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,024 | 72 | 0.44063 | 0.37148 | 213 | 595 |
| 0.5 | 5,298 | 389 | 0.43583 | 0.35955 | 221 | 669 |
| 0.25 | 4,676 | 302 | 0.44066 | 0.36125 | 261 | 785 |

The primary contrast of exponent 0.5 against the original ranking changed macro-F1 by −0.00480 [−0.01687, +0.00696]. Among short replies it detected one more hostile reply at the cost of 24 extra false alarms. The 0.25 sensitivity check also showed no clear improvement. Default training keeps the original ranking.

## Can word evidence control the band directly?

Freeze the first-stage direction and its original half-width W0 from each round 685,742 refit. Replace the style-based second stage with `max(0, W0 + gain * x // (1 + words))`, where x is the signed word sum or its absolute value. Try zero and both signs of powers of two from 1 through 64. Select on inner macro-F1 with the scores interface and full 1,024-byte cap. The primary contrast is against the existing sequential procedure. Report the fixed W0 control and short replies too. Use the same discussion folds without consulting the local validation split.

In the [five folds](results/word-band.json), pooled macro-F1 was **0.44063 for sequential selection, 0.43401 for fixed W0 and 0.43101 for the word-dependent band**. Short-reply scores were 0.37148, 0.37023 and 0.37023 respectively. Against sequential selection, the word-dependent band changed macro-F1 by −0.00962 [−0.01718, −0.00197]. Hostile hits fell from 213 to 208 and false alarms rose from 595 to 616. Four folds selected a nonzero gain, one chose zero. We retained the existing procedure.

## Limiting amplification on short replies

[Length normalization research](https://ecommons.cornell.edu/entities/publication/a5ea04f7-4f3a-4945-a74c-349f813d6b3e) examines systematic length effects in retrieval. We tested a separate formula for replies. Refit the round 685,742 settings, freeze weights and style adjustments, then select K from 2 through 11 on the inner search split. The denominator is `max(K, 1 + word count)`. K = 2 reproduces the original formula on nonempty text. Each new candidate includes the scores API and must fit in 1,024 bytes.

The [five folds](results/floors.json) chose 3, 10, 11, 11 and 10. Files ranged from 970 to 1,017 bytes. Pooled macro-F1 rose from 0.44063 to 0.44447, a change of +0.00384 [paired 95% interval +0.00086, +0.00663]. Accuracy rose from 50.59% to 51.03%. For 797 short replies, macro-F1 rose from 0.37148 to 0.39703. False alarms fell from 178 to 138, but hostile hits fell from 33 to 28 of 90. The folds informed earlier exploration. Intervals omit multiple comparisons.

## Can richer training signals help without adding inference code?

We compared the new floor procedure with three changes to the ridge fits. Keep the style counts, hard labels for scoring, discussion folds and complete byte budget fixed. The primary comparison uses adjacent words against the floor procedure. A unigram teacher controls for smoothing. A separate arm weights each fitting row by `1/(1+nicenasty_unsure)`, normalized to mean one. This field is a proxy. It does not give individual votes.

For each held-out **fitting** group, fit a balanced logistic regression (C = 4) and sublinear word TF-IDF (minimum three documents, at most 50,000 features) on the other fitting groups only. Use unigrams alone or unigrams plus adjacent pairs. Average the true direction target with predicted friendly minus hostile probability. The compact predictor never reads the teacher, quote or survey fields. Report pooled macro-F1, short replies and hostile errors. Select nothing on outer scores.

The design draws on [model compression](https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf), [word pairs](https://aclanthology.org/P12-2018/) and [work on disagreement](https://aclanthology.org/2021.naacl-main.204/). The models here are non-neural. Results on other tasks do not establish gains on this one.

[Paired results](results/teachers.json) pool 6,157 out-of-fold predictions. Several candidates initially exceeded the byte cap. Storing a constant width only once and resetting both scores just before returning on blank input allowed all arms to keep the scores API. Every baseline file matches the preceding study.

| Procedure | Macro-F1 | Accuracy | Short macro-F1 | Hostile hits | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| floor-1024 | 0.44447 | 51.03% | 0.39703 | 208 | 555 |
| unigram-1024 | 0.43975 | 50.93% | 0.35600 | 185 | 490 |
| bigram-1024 | 0.43461 | 49.37% | 0.35935 | 232 | 679 |
| uncertainty-1024 | 0.43770 | 50.25% | 0.39706 | 222 | 606 |

The bigram teacher changed macro-F1 by −0.00986 [−0.02305, +0.00383] versus the floor procedure. Uncertainty weighting found eight more hostile short replies with three more false alarms, but lost 0.00677 macro-F1 overall. None of the three changes entered default training.

## Direct tests of word order

Fix 16-bit IDs, ridge α = 256, 16 joint codes, evidence gain 0.5, the complete byte cap and the existing discussion folds. Select 40, 64 or 80 IDs and no length scaling or a denominator of word count plus 1 or 24 on each inner search split. Compare words, words with adjacent pairs, and words with each adjacent pair sorted internally. The primary comparison is ordered versus unordered pairs. Both retain adjacency. Hash collisions can still affect the contrast.

In each arm, compare ranking by absolute direction coefficient with ranking by the Euclidean norm of direction and scaled evidence. Multiply both by fitting document frequency to the power 0.35. Export both scores, floor the half-width at zero and give ties to neutral. Report short replies, hostile errors and a comparison with the denominator floor procedure.

In the [grouped results](results/order.json), `both` means both axes influence ID selection. `words` uses individual words, `ordered` adds adjacent word pairs and `unordered` adds pairs sorted internally. Hits and false alarms cover all replies.

| Procedure | Macro-F1 | Accuracy | Short macro-F1 | Hostile hits | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| floor-1024 | 0.44447 | 51.03% | 0.39703 | 208 | 555 |
| words-1024 | 0.44064 | 50.80% | 0.36195 | 190 | 499 |
| ordered-1024 | 0.44728 | 50.22% | 0.34974 | 222 | 565 |
| unordered-1024 | 0.44294 | 50.09% | 0.33176 | 211 | 558 |
| wordsboth-1024 | 0.44505 | 50.01% | 0.40945 | 228 | 595 |
| orderedboth-1024 | 0.44236 | 50.87% | 0.36226 | 195 | 528 |
| unorderedboth-1024 | 0.45047 | 51.16% | 0.33709 | 204 | 505 |

With direction ranking, ordered minus unordered gave +0.00434 [−0.00531, +0.01395]. With two-axis ranking the difference was −0.00811 [−0.01827, +0.00148]. Neither contrast shows a reliable order advantage. The highest overall score came with just four detections among 90 hostile short replies, compared with 28 for the baseline.

The ordered control kept 304 IDs counted across folds. In the fitting data, 221 occurred as both words and pairs. Just 37 occurred exclusively as pairs. The counts do not show whether a collision helps or hurts.

### A separate bit for words and pairs

Keep the low 16 bits of CRC32. Put a word (0) or pair (1) marker in an unused high bit of the four-bit code's storage byte. Each entry still takes three bytes. Count the extra decoding code. All within-word and within-pair collisions stay fixed. The primary comparison is tagged versus untagged ordered pairs with direction ranking. Repeat for the other three combinations without further changes.

| Model | Macro F1 | Accuracy | Short F1 | Hostile TP | Hostile FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| tagged-1024 | 0.45160 | 51.84% | 0.35960 | 198 | 485 |
| taggedboth-1024 | 0.44293 | 51.08% | 0.36407 | 198 | 525 |
| taggedunordered-1024 | 0.45139 | 51.10% | 0.36034 | 209 | 508 |
| taggedunorderedboth-1024 | 0.44820 | 50.20% | 0.35931 | 236 | 610 |

The marker gained 0.00432 macro F1 [−0.00421, +0.01303] in the primary comparison. Tagged models kept 3–14 pair IDs per fold in that comparison. They detected 9 of 90 hostile short replies with 41 false alarms. This leaves considerable uncertainty about the overall gain and a clear short-reply weakness.

### What happens after a short reply hits the table?

On the five held-out training folds, 73 of 90 hostile replies with at most ten words hit a retained tagged ID. Only nine were detected. Freeze each selected ordered, direction-ranked tagged model. For nonempty short replies halve the direction shift, the neutral cutoff or both, rounding toward zero. The primary contrast halves both against the frozen model on short replies. Also try choosing both multipliers independently from 0, ¼, ½, ¾ and 1 on the full inner search score. Count code bytes and fall back to the original if an adjustment does not fit. Report hostile hits and false alarms alongside macro F1. Longer replies must remain identical.

| Model | Macro F1 | Accuracy | Short F1 | Hostile TP | Hostile FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| tagged-1024 | 0.45160 | 51.84% | 0.35960 | 198 | 485 |
| halfshift-1024 | 0.45318 | 51.66% | 0.33624 | 203 | 496 |
| halfcut-1024 | 0.44793 | 52.15% | 0.37598 | 203 | 502 |
| halfboth-1024 | 0.44777 | 51.39% | 0.36615 | 208 | 540 |
| tunedcuts-1024 | 0.45068 | 51.31% | 0.36584 | 216 | 551 |

The last two columns count all replies. On short replies, halving both terms changed macro F1 by +0.00655 [−0.01947, +0.03062]. It raised hostile detections from 9 to 19 and false alarms from 41 to 96. Overall macro F1 fell by 0.00383. The tuned version detected 27 with 107 false alarms and made no changes in one fold. Each fixed adjustment fit in all five folds. We keep this as a [diagnostic](results/short.json) only.

### Should fitting also divide by length?

The floor procedure learns from raw counts but divides the inference sum by a length term. Test scaling each fit row by `1/max(5, words+1)` in both tables. Keep class and long-reply weights fixed. Rescale each design matrix by a single constant to preserve its weighted sum of squared entries before ridge fitting. Compare with the unchanged floor procedure on overall macro F1. Controls scale only byte triples, only words or both with an inverse square root. Refit both axes in each fold with the same search grid and byte budget. No new inference operations.

| Model | Macro F1 | Accuracy | Short F1 | Hostile TP | Hostile FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| strictfit-1024 | 0.44447 | 51.03% | 0.39703 | 208 | 555 |
| normbyte-1024 | 0.43356 | 49.34% | 0.37413 | 221 | 611 |
| normword-1024 | 0.43664 | 49.86% | 0.38108 | 234 | 687 |
| normboth-1024 | 0.43819 | 49.85% | 0.37884 | 234 | 617 |
| normroot-1024 | 0.43436 | 48.89% | 0.36463 | 256 | 758 |

In the first run, some first-stage winners lacked space for scores. We reran every arm charging for the full scores interface during both stages. This unscaled control (`strictfit`) reproduced the floor procedure's confusion counts. The [two-table comparison](results/scaling.json) lost 0.00628 macro F1 [−0.01989, +0.00680]. It found 26 more hostile replies with 62 more false alarms. We keep raw fit counts. The stricter byte check now applies to new conditional rounds.

### Sharing a vector table with writing style

Add one categorical observation per message to the tagged word and pair model. Fit its one-hot columns jointly with the lexical counts and quantize them with the same 16 pairs of numbers. Reserve one code per possible state, even for an unseen state. Keep the existing lexical ranking grid (40, 64, 80) and count the extra Python and data inside 1,024 bytes. Compare all against the same tagged model. The main comparison uses the eight combinations of exclamation mark, digit and initial uppercase from the released model. Controls use question and exclamation marks, or question mark and at most ten words. The features were chosen after previous experiments on these discussions. We test a representation change, without claiming an independent test of the features.

| Model | Macro F1 | Accuracy | Short F1 | Hostile TP | Hostile FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| surface-1024 | 0.45107 | 50.38% | 0.37495 | 249 | 665 |
| marks-1024 | 0.45835 | 51.88% | 0.34683 | 215 | 518 |
| brief-1024 | 0.45715 | 52.40% | 0.31019 | 197 | 460 |

The planned eight-state comparison changed macro F1 by −0.00053 [−0.00986, +0.00812] against the tagged control. The [marks variant](results/states.json) produced the highest pooled macro F1, but only detected 3 of 90 hostile short replies. It lost 0.05020 short macro F1 [−0.09294, −0.00662] against the floor procedure. Overall gains do not establish better performance across lengths.

### Giving short replies a separate vote

For each candidate table and length adjustment, choose the two cuts using 75% overall macro F1 and 25% short macro F1 on the inner search split. Keep the original grid, the byte cap and selection by overall inner macro F1 between tables. Main comparison against the unadjusted `marks` model on short replies. Include the tagged model without style as a control, and also try equal weight for both scores. Do not use outer scores or validation labels in this choice.

| Model | Macro F1 | Accuracy | Short F1 | Hostile TP | Hostile FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| marksquarter-1024 | 0.45085 | 51.42% | 0.35296 | 210 | 541 |
| marksequal-1024 | 0.44784 | 50.72% | 0.37224 | 251 | 692 |
| taggedquarter-1024 | 0.44699 | 50.87% | 0.37756 | 229 | 625 |
| taggedequal-1024 | 0.44507 | 49.63% | 0.38028 | 268 | 762 |

The [25% short vote](results/subgroup.json) changed short macro F1 by +0.00613 [−0.00854, +0.02009] for the marks model, still detecting 3 of 90 hostile short replies. Overall macro F1 changed by −0.00750 [−0.01441, −0.00045]. Equal weights raised short detections to 14 with 67 false alarms. We keep the overall objective for automatic search.

### Can a different rounding rule preserve the learned scores?

[Nagel et al. (2020)](https://proceedings.mlr.press/v119/nagel20a.html) studied adaptive rounding of neural networks. Here we can evaluate a quadratic error directly for a linear score. Use the fixed 375-bucket fit and the original four-bit scale. Let `r` be the difference between an integer table and its floating-point target in those units. Let `G` be the weighted, centered Gram matrix of fitting counts, with the same row weights as ridge. Start from nearest rounding and repeatedly take the single integer coordinate change that reduces `rᵀ(G + αI)r` most. Stop at a local minimum or 375 changes. Keep all entries in [−7, 7].

Compare to strict nearest rounding on pooled macro F1. A second arm sets α to zero for rounding only. Keep the word table, score API, complete byte cap, two-stage calibration and length grid. Fall back to the strict control if no scored program fits. Measure the quadratic loss reduction on fitting rows separately from prediction changes on other discussions.

| Model | Macro F1 | Accuracy | Short F1 | Hostile TP | Hostile FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| ridgeround-1024 | 0.43891 | 49.86% | 0.36823 | 242 | 683 |
| scoreround-1024 | 0.44039 | 50.19% | 0.36581 | 220 | 601 |

The [ridge-aware rule](results/rounding.json) changed 5–9 entries per fold. Its summed quadratic error fell by 25.0%, while macro F1 changed by −0.00556 [−0.01446, +0.00353] against strict nearest rounding. With no penalty, score reconstruction error fell by 65.3% and macro F1 changed by −0.00408. Neither needed a fallback. Better reconstruction of a fitted score did not carry over to classification on other discussions. Keep nearest rounding.

## Reproduction

Each command below prints an aggregate report to standard output and leaves training checkpoints alone. The script accepts `--workers 1` to reduce memory use.

```sh
.tone/env/bin/python -m research.vectors --style
.tone/env/bin/python -m research.vectors --channels
.tone/env/bin/python -m research.vectors --separate
.tone/env/bin/python -m research.vectors --scores
.tone/env/bin/python -m research.vectors --releases
.tone/env/bin/python -m research.vectors --joint
.tone/env/bin/python -m research.vectors --ratings
.tone/env/bin/python -m research.vectors --coverage
.tone/env/bin/python -m research.vectors --word-band
.tone/env/bin/python -m research.vectors --floors
.tone/env/bin/python -m research.vectors --teachers
.tone/env/bin/python -m research.vectors --order
.tone/env/bin/python -m research.vectors --short
.tone/env/bin/python -m research.vectors --scaling
.tone/env/bin/python -m research.vectors --states
.tone/env/bin/python -m research.vectors --subgroup
.tone/env/bin/python -m research.vectors --rounding
```

```powershell
.\.tone\env\Scripts\python.exe -m research.vectors --style
.\.tone\env\Scripts\python.exe -m research.vectors --channels
.\.tone\env\Scripts\python.exe -m research.vectors --separate
.\.tone\env\Scripts\python.exe -m research.vectors --scores
.\.tone\env\Scripts\python.exe -m research.vectors --releases
.\.tone\env\Scripts\python.exe -m research.vectors --joint
.\.tone\env\Scripts\python.exe -m research.vectors --ratings
.\.tone\env\Scripts\python.exe -m research.vectors --coverage
.\.tone\env\Scripts\python.exe -m research.vectors --word-band
.\.tone\env\Scripts\python.exe -m research.vectors --floors
.\.tone\env\Scripts\python.exe -m research.vectors --teachers
.\.tone\env\Scripts\python.exe -m research.vectors --order
.\.tone\env\Scripts\python.exe -m research.vectors --short
.\.tone\env\Scripts\python.exe -m research.vectors --scaling
.\.tone\env\Scripts\python.exe -m research.vectors --states
.\.tone\env\Scripts\python.exe -m research.vectors --subgroup
.\.tone\env\Scripts\python.exe -m research.vectors --rounding
```
