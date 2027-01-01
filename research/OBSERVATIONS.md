# Which parts of a reply should the model count?

English | [简体中文](OBSERVATIONS-zh_CN.md) · [Research summary](HISTORY.md) · [Earlier vector tables](VECTORS.md)

## Evaluation

Each study uses the same 6,157 IAC training replies and 1,127 discussions as the [earlier comparisons](VECTORS.md). In each of five rotations, fit on three groups, select on one, then predict the remaining group. Verify exported predictions in isolated Python. The 1,024-byte limit includes the weights, both scores, CLI and training entry point. The reference refits the length-floor procedure in every rotation. The historical test, local validation and reader study stay outside these comparisons.

Pool the five sets of predictions before computing macro F1. Report short replies separately (at most ten whitespace-separated words, 797 replies including 90 hostile). Use 2,000 paired discussion resamples for descriptive 95% intervals. These do not cover model selection, refitting or repeated comparisons on this domain.

Reproduce with the [training environment](../TRAINING.md). Replace `tokens` with the study name in the linked result file, omitting `.json`. Add `--workers 1` to limit memory use. The command prints aggregate JSON and leaves the checkpoint untouched.

```sh
.tone/env/bin/python -m research.observations --study tokens
```

```powershell
.\.tone\env\Scripts\python.exe -m research.observations --study tokens
```

## Counting words and punctuation

[Justo et al.](https://www.sciencedirect.com/science/article/abs/pii/S0950705114002226) studied surface cues for nastiness. [Wang and Manning](https://aclanthology.org/P12-2018/) compared binary and count features on other text classification tasks. We test whether preserving punctuation and limiting repetition affect this three-class decision.

Hold the [tagged model](VECTORS.md) settings fixed. Use balanced ridge with α = 256, a shared 16-entry vector table, evidence gain 0.5 and direction-based ranking. Choose 40, 64 or 80 lexical IDs and the original three length options on inner macro F1. Cross three choices.

- Trim edge punctuation or split each of the same punctuation characters into its own token, including inside words.
- Count every occurrence or count each distinct ID once per reply. Different IDs can share a vector.
- Use single tokens alone or add adjacent ordered pairs with a separate type bit.

The primary comparison is split versus trimmed tokens with pairs and binary counts. Measure both the overall macro F1 difference and short hostile detections with false alarms. The denominator and short group always use the original whitespace word count.

| [Model](results/tokens.json) | Max B | Macro F1 | Accuracy | Short macro F1 | Short hits / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| floor | 1017 | 0.44447 | 51.03% | 0.39703 | 28 | 138 |
| words | 898 | 0.44064 | 50.80% | 0.36195 | 7 | 24 |
| wordsonce | 925 | 0.44469 | 49.85% | 0.35949 | 19 | 100 |
| tagged | 976 | 0.45160 | 51.84% | 0.35960 | 9 | 41 |
| taggedonce | 987 | 0.43642 | 49.80% | 0.34402 | 14 | 77 |
| split | 996 | 0.45575 | 52.15% | 0.39281 | 17 | 57 |
| splitonce | 927 | 0.44980 | 51.39% | 0.38766 | 20 | 81 |
| pairs | 1015 | 0.45105 | 51.79% | 0.38573 | 16 | 59 |
| pairsonce | 1005 | 0.44569 | 50.32% | 0.37915 | 25 | 118 |

Names ending in `once` use distinct IDs. The primary contrast (`pairsonce` minus `taggedonce`) gave +0.00928 [−0.00380, +0.02333] overall and +0.03512 [+0.00253, +0.07076] on short replies. It found 11 additional hostile short replies and raised 41 additional false alarms. Without pairs or deduplication, keeping punctuation raised macro F1 over trimmed words by 0.01511 [+0.00297, +0.02794]. The comparison with the current floor procedure is less conclusive, +0.01128 [−0.00475, +0.02648].

The `splitonce` table had at least one matching ID for all 90 hostile short replies but detected only 20. Coverage alone does not explain the misses.

## Does the position of a token matter?

[Pang et al.](https://aclanthology.org/W02-1011/) tried relative position in movie reviews. Here we test extra observations for a reply’s first and last tokens. Retain all ordinary split-token counts. Add one extra copy of each token in the first and last three positions. In `edges3`, those two windows have separate IDs. In `pooled3` they share IDs. Count both copies if windows overlap. Keep the same ranking, tuning and budget as `split`. Repeat with one token per end.

The primary contrast is `edges3` against `pooled3` on overall macro F1. After selection, also swap the two end tables without changing the text or refitting. Report how many labels actually change and how the swap affects macro F1. This probes the fitted model's use of position. It cannot establish that a token swap in natural language preserves the intended label.

| [Model](results/positions.json) | Max B | Macro F1 | Accuracy | Short macro F1 | Short hits / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| split | 996 | 0.45575 | 52.15% | 0.39281 | 17 | 57 |
| pooled1 | 956 | 0.45670 | 51.97% | 0.40186 | 16 | 50 |
| edges1 | 1011 | 0.44872 | 51.29% | 0.38073 | 14 | 61 |
| swap1 | 1011 | 0.44837 | 51.76% | 0.37168 | 10 | 50 |
| pooled3 | 990 | 0.44635 | 51.02% | 0.38575 | 24 | 89 |
| edges3 | 1016 | 0.44677 | 50.98% | 0.37289 | 22 | 104 |
| swap3 | 1016 | 0.44732 | 51.88% | 0.37892 | 18 | 89 |

The three-token comparison gave +0.00042 [−0.00902, +0.00980]. In the five selected `edges3` programs, 48 IDs referred to the opening and 15 to the ending. Swapping them changed 758 of 6,157 predictions but slightly raised macro F1 (+0.00055). The one-token swap changed 286 predictions. The classifier uses position, with no clear benefit from distinguishing the two ends here. Swap rows are diagnostic and never enter selection.

## Which observations earn space in a small table?

[Das and Kempe](https://arxiv.org/abs/1102.3975) analyze forward regression. [Pahikkala et al.](https://arxiv.org/abs/1003.3570) select ridge predictors by leave-one-out performance. Here the selection criterion is the exact drop in a weighted, regularized fitting objective at each step. A feature correlated with an already selected one must explain enough of the remaining error to earn a slot.

Use the split-token counts and unchanged grid. Compare the existing ranking (`split`), refitting both columns on those same retained IDs (`refit`), forward selection by direction (`forward`) and by both coordinates (`dual`). Preserve the sample weights from the eligible vocabulary. Do not charge the intercept a penalty. The targets are D = F−H and E = F+H−2N for class indicators F, N and H. For joint selection add 0.25 times the drop on E to the drop on D, matching the squared evidence gain. Each prefix is refit before quantization. The primary contrast is `dual` minus `refit` on overall macro F1. Compare with direction-only selection to isolate the effect of the second target. No fit-time matrix enters the program.

| [Model](results/selectors.json) | Max B | Macro F1 | Accuracy | Short macro F1 | Short hits / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| split | 996 | 0.45575 | 52.15% | 0.39281 | 17 | 57 |
| refit | 855 | 0.45109 | 50.87% | 0.39412 | 15 | 51 |
| forward | 997 | 0.45413 | 51.78% | 0.38600 | 13 | 41 |
| dual | 989 | 0.45185 | 51.00% | 0.38961 | 22 | 83 |

Joint forward selection gained 0.00077 [−0.00910, +0.01073] against refitting. Against direction-only selection the difference was −0.00227 [−0.01135, +0.00681]. Across all replies, joint selection found 49 more hostile examples than the original split-token ranking but added 194 false alarms. No consistent gain justified changing the default selection rule.

## Can the same word ID carry two independent weights?

Freeze each fold's length-floor direction, including all 375 byte weights, up to 24 selected word IDs and their direction weights. Use direct lookup to free source bytes. Compare the original style-dependent band, its fixed initial width, a second signed byte per retained word trained on neutrality, and a second byte trained after accounting for the signed and absolute direction. Check the exact integer direction on every scoring reply.

Use class-balanced ridge on the retained word counts to predict 3N−1. Reuse the word penalty. Leave the intercept and, in the conditional arm, the two direction terms unpenalized. These terms are computed on the fitting replies using their fitted model and discarded after fitting. Scale the word coefficients to integer peaks 4, 8, 16, 32, 64 or 127. Add 16 times the new word sum divided by the original denominator, rounding down. Clamp the resulting width at zero. Select by inner macro F1 including the constant-width fallback. Compare the conditional arm with the original band first. Record how often a word adjustment fits and wins.

| [Model](results/widths.json) | Max B | Macro F1 | Accuracy | Short macro F1 | Short hits / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| constant | 955 | 0.43695 | 50.04% | 0.38760 | 31 | 142 |
| neutrality | 1003 | 0.43824 | 50.24% | 0.38760 | 31 | 142 |
| conditional | 1003 | 0.43718 | 50.15% | 0.38760 | 31 | 142 |

The independently learned word column won against the constant fallback in three of five folds for each method. The conditional model changed overall macro F1 by −0.00729 [−0.01440, −0.00002] against the original style band and +0.00024 [−0.00240, +0.00279] against the constant. Both word models had the same short confusion counts as the constant. No direction score changed. The sparse second column remains experimental.

## Can one learned correction improve both scores?

Start from the direct-lookup release procedure and hold its scores fixed before correction. For each trimmed word ID present in at least 1% of fitting replies, ask how the loss would change if we added a constant to D and W whenever that ID appears. A repeated word activates the correction only once. No token is supplied by hand.

Use class-balanced softmax loss on logits `(D, W, −D) / T`, with T equal to the mean initial half-width on fitting rows, floored at one. These are training scores, not calibrated probabilities. Sum the gradient and full two-by-two Hessian for each ID and add 16 to both diagonal entries. Rank IDs by predicted loss reduction from one Newton step. [Chen and Guestrin](https://arxiv.org/abs/1603.02754) describe related second-order boosting. This small update has two coupled coordinates and one binary condition. It fits the errors of an in-sample predictor, which can bias the estimates.

The inner split selects among the original model and the top 16 fitting IDs with step factors ⅛, ¼, ½ or 1. Round to integer shifts and constrain every resulting W to be nonnegative. Control arms solve for only one coordinate. The primary comparison is both coordinates versus unchanged scores on overall macro F1. The 1,024 bytes include the ID, both shifts and all lookup code.

| [Model](results/residuals.json) | Max B | Macro F1 | Accuracy | Short macro F1 | Short hits / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| direction | 1001 | 0.44225 | 49.96% | 0.39583 | 29 | 141 |
| width | 1001 | 0.44696 | 51.45% | 0.39572 | 28 | 140 |
| coupled | 1010 | 0.44325 | 50.04% | 0.39551 | 29 | 142 |

The coupled update found 255 of 745 hostile replies, versus 208 for the unchanged procedure. It also increased false alarms from 555 to 713. Overall macro F1 changed by −0.00122 [−0.00747, +0.00479] versus unchanged scores and +0.00100 [−0.00500, +0.00697] versus updating direction alone. The width-only change relative to the original was +0.00249 [−0.00208, +0.00704]. Keep this as a research comparison.

## Fitting the three classes together

Fit a [multinomial logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) on split tokens with the same fitting rows and sample weights as ridge. For each ID project its three class coefficients F, N and H onto direction F−H and evidence F+H−2N. The two sums E+D and E−D represent twice the friendly and hostile margins over neutral before quantization. Let the existing two search cuts handle the intercept. The exported program still adds integers. It cannot return calibrated probabilities.

Use L2 regularization with C = 3/256. At equal class probabilities the softmax loss has curvature 1/3 on centered class contrasts, so this matches the relative ridge penalty locally. Hold the vector table, budget, ranking, lengths and inner selection fixed. The primary comparison is multinomial against ridge on split token counts. Repeat with binary IDs, then use joint ranking as a separate control for both objectives. Check short hostile recall alongside pooled macro F1.

| [Model](results/losses.json) | Max B | Macro F1 | Accuracy | Short macro F1 | Short hits / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| splitjoint | 937 | 0.44552 | 50.93% | 0.40239 | 23 | 91 |
| logit | 915 | 0.45557 | 51.66% | 0.36627 | 14 | 61 |
| logitonce | 982 | 0.44938 | 51.18% | 0.39268 | 25 | 117 |
| logitjoint | 997 | 0.44901 | 51.88% | 0.37769 | 13 | 51 |

The controls `split` and `splitonce` reproduce the first table. Logistic loss changed overall macro F1 by −0.00017 [−0.01107, +0.01084] against the matched count baseline and short macro F1 by −0.02654 [−0.06294, +0.00799]. With binary IDs the overall change was −0.00042 and with joint ranking +0.00349. All three overall intervals include zero. We keep ridge in the regular schedule.

## Mixing byte triples with punctuation tokens

Keep the 375 byte-triple weights, the 24-ID word budget, strengths and length denominator of the release procedure. Compare trimmed words with split tokens in the second table. Repeat both with once-per-ID contributions in that table only. Refit the word coefficients, cuts, writing states and minimum denominator on their usual splits. Use the smaller direct byte lookup and charge the public scores interface before selecting states in all four arms. This can change the trimmed baseline relative to the original floor procedure, so include both. Compare split versus trimmed counts first, then check the other contrasts and short replies. Keep the grouped partitions fixed.

| [Model](results/mixtures.json) | Max B | Macro F1 | Accuracy | Short macro F1 | Short hits / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| trimmed | 1004 | 0.44442 | 51.02% | 0.38720 | 29 | 144 |
| mixed | 1020 | 0.44107 | 50.77% | 0.38196 | 25 | 120 |
| trimmedonce | 1017 | 0.43279 | 49.91% | 0.35419 | 33 | 188 |
| mixedonce | 1018 | 0.42936 | 49.10% | 0.33506 | 39 | 248 |

With repeated counts, splitting punctuation changed overall macro F1 by −0.00336 [−0.01315, +0.00608] against the trimmed control. Capping occurrences within the split table raised short hostile hits from 25 to 39 but raised short false alarms from 120 to 248. Short macro F1 changed by −0.04690 [−0.08117, −0.01278]. Splitting punctuation remains a vector search option. The published byte model keeps trimmed word counts.

## A length-dependent neutral band

A large absolute direction in a short reply can result from a few byte collisions. We test whether short messages need a different half-width when the word table contributes nothing. A zero word sum also includes cancellation. Start from the direct, score-preserving export of the original floor procedure in each fold. Keep every direction fixed. For nonempty replies of L words try

`W' = max(0, W + g × max(0, K − L))`.

The inner split chooses K from 4, 7, 11, 16, 24 and 32. Try zero and both signs of powers of two through 64 for g. Compare changing all replies, only those with a zero word sum, only those with a nonzero sum and independent slopes with the same K. Retain the unmodified file when a candidate is too large or fails to improve search macro F1. The primary comparison is the zero-sum arm versus the original procedure. Check short hostile hits and false alarms. Require a positive lower endpoint on overall paired macro F1, no short macro F1 loss and improvement on the standard inner split before considering a release change. All splits have been used for exploration.

| [Model](results/ramps.json) | Max B | Macro F1 | Accuracy | Short macro F1 | Short hits / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 1001 | 0.44316 | 50.87% | 0.38425 | 26 | 137 |
| missing | 1007 | 0.44382 | 50.87% | 0.38184 | 24 | 126 |
| active | 1005 | 0.44343 | 51.18% | 0.39350 | 22 | 117 |
| separate | 1013 | 0.44502 | 51.31% | 0.38924 | 17 | 94 |

All exported direction scores matched. Changing the width for a zero word sum (`missing`) changed overall macro F1 by −0.00065 [−0.00435, +0.00321]. The two-slope arm (`separate`) changed overall macro F1 by +0.00055 [−0.00470, +0.00578] and short macro F1 by −0.00779. It lost 11 short hostile hits for 44 fewer false alarms. None met the criteria for publication. We did not use local validation to select slopes.

## Is the second score worth keeping?

In each fold compare the original procedure to an exact constant-width control at the same D. Choose the smallest nonnegative integer width maximizing search macro F1. Move all replies with equal absolute direction together. Zero direction always implies neutral. This is also the control used by [checkpoint review](../TRAINING.md). The main comparison is the original minus the constant control.

Two additional procedures adjust the existing width table on search only. Try `max(0, floor(g × W) + b)` with g fixed at one, or g in {0, ½, 1, 2, 4}. For each gain, sweep every distinct decision change in b, starting with all widths zero. Include the unchanged program. Resolve equal scores by file size then source order. Store the adjusted widths directly. Verify the direction of every exported prediction. The constant control intentionally ignores the original widths.

| [Model](results/ablations.json) | Max B | Macro F1 | Accuracy | Short macro F1 | Short hits / 90 | Short false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 954 | 0.43845 | 50.15% | 0.38893 | 31 | 142 |
| shift | 971 | 0.44037 | 50.74% | 0.39511 | 27 | 136 |
| gain | 964 | 0.44233 | 50.92% | 0.39569 | 29 | 139 |

The five constant half-widths were 94, 94, 57, 89 and 89. Relative to these controls, the original procedure classified 54 more replies correctly (3,142 versus 3,088). It gained 45 friendly and 10 neutral hits and lost one hostile hit. Overall macro F1 changed by +0.00602 [−0.00168, +0.01356] and short macro F1 by +0.00810 [−0.00674, +0.02201]. The intervals include zero.

The offset-only recalibration changed overall macro F1 by −0.00410 [−0.00784, −0.00067] versus the original. Allowing the gain to change gave −0.00214 [−0.00729, +0.00295]. Neither entered routine training. Each optional `calibration` pair records twice the gain followed by the offset.
