# Archived evaluation of held-out forum replies

English | [简体中文](README-zh_CN.md) · [Project home](../README.md) · [Research summary](HISTORY.md)

This page covers only the programs frozen for this study. See the [research summary](HISTORY.md) for the current release.

The 997-byte rules predicted neutral for **1,331 of 1,677 replies**. They identified 9 of the 199 hostile replies. A 631-byte ridge model trained on this forum identified 52, with 93 false alarms. Even the best observed macro-F1 was only 0.454.

The [held-out record](results/held-out.json) covers 328 discussions. Each [model](results/development.json) saw the same replies. The primary score is the unweighted mean of friendly, neutral and hostile F1, counting undefined scores as zero. The 95% intervals use 2,000 paired resamples of whole discussions with seed 20261229. They describe sampling uncertainty within this split. They exclude model-selection uncertainty and domain shift.

## Frozen rules and constants

| Method | Bytes | Macro-F1 | 95% interval | Accuracy | Hostile precision | Hostile recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| always-neutral | — | 0.183 | [0.175, 0.191] | 37.9% | 0.0% | 0.0% |
| train-majority | — | 0.223 | [0.213, 0.232] | 50.2% | 0.0% | 0.0% |
| lexicon-154 | 154 | 0.269 | [0.245, 0.293] | 38.9% | 24.1% | 6.5% |
| nano | 154 | 0.222 | [0.209, 0.236] | 38.9% | 14.3% | 0.5% |
| lexicon-364 | 360 | 0.234 | [0.217, 0.253] | 38.7% | 19.0% | 2.0% |
| micro | 364 | 0.256 | [0.237, 0.275] | 39.7% | 25.0% | 1.5% |
| lexicon-997 | 888 | 0.250 | [0.226, 0.275] | 38.6% | 33.3% | 4.0% |
| tone | 997 | 0.297 | [0.271, 0.323] | 41.0% | 23.1% | 4.5% |
| reference | 9705 | 0.268 | [0.244, 0.289] | 39.9% | 25.7% | 4.5% |

The training majority is friendly. [Fixed lexicons](../benchmarks/fixed) were written with AI assistance and frozen before scoring. Their suffixes indicate ceilings. Actual bytes count the complete UTF-8 Python file including imports, parameters and newlines. This excludes the Python interpreter, runtime memory and training costs. Nano scored below the equal-size fixed lexicon. Comparison with an image classifier of the same file size would say nothing about the relative tasks or computational methods.

## Models trained on these forums

| Method | Bytes | Macro-F1 | 95% interval | Accuracy | Hostile precision | Hostile recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| greedy-154 | 150 | 0.422 | [0.398, 0.446] | 46.8% | 23.7% | 37.7% |
| greedy-364 | 361 | 0.413 | [0.388, 0.437] | 44.8% | 23.0% | 42.7% |
| greedy-997 | 996 | 0.406 | [0.381, 0.432] | 43.4% | 21.8% | 45.2% |
| ridge-word | 631 | 0.454 | [0.428, 0.477] | 51.7% | 35.9% | 26.1% |
| ridge-word-float | — | 0.440 | [0.410, 0.467] | 52.5% | 32.5% | 20.1% |
| ridge-char | 600 | 0.416 | [0.391, 0.440] | 50.0% | 23.7% | 18.6% |
| ridge-char-float | — | 0.414 | [0.389, 0.437] | 48.1% | 23.7% | 23.1% |
| word-nb | — | 0.390 | [0.364, 0.413] | 54.3% | 36.8% | 3.5% |
| char-svm | — | 0.452 | [0.421, 0.481] | 53.0% | 28.6% | 27.1% |

These models used 6,157 in-domain training labels. The shipped rules had no such access. Word ridge exceeds Tone by 0.157 macro-F1, with a paired 95% interval of [0.127, 0.188]. That difference mixes representation, training data and model selection. The 0.002 gap to the character SVM does not support a superiority claim. The highest accuracy came from Naive Bayes, which found only 7 of 199 hostile replies.

- [Greedy search](lexical.py) starts with no project vocabulary. Two groups of whole words are checked in priority order. A third class is the fallback. ASCII words need at least 12 training documents. Each step maximizes training macro-F1 gain, either directly or per added byte. For each of six class orders and two penalties, evaluate the last prefix fitting each budget. The selected 150-byte program treats `your` as evidence of hostility and defaults to friendly. Adding words lowered held-out macro-F1.
- [Ridge regression](hashed.py) maps friendly, neutral and hostile to +1, 0 and −1. Lowercased words and punctuation, or overlapping character trigrams within lines, map by CRC-32 into binary buckets. Repeats in a bucket count once. Different features can collide. Class-balanced ridge uses α = 32. Candidate widths were 512, 2,048, 8,192 and 32,768. Scale coefficients by the largest integer from 1 to 64 that fits the 997-byte budget with reserved threshold space. Round, clip to signed bytes, shift by 128, then compress with zlib and Base85. The two cut points target training cumulative frequencies of 10/20/30% and 40/50/60%. The float controls retain the same coefficients before rounding and the same thresholds in the original units.
- Both deployed research controls selected 512 buckets and scale 64. The word model has 448 nonzero weights, the character model 443. Float-to-byte differences need not be improvements on another sample. Development macro-F1 selects variants, with shorter source breaking ties. [All 36 decision-list and 72 ridge trials](results/development.json) are retained.
- [Unrestricted baselines](classical.py) use word-count multinomial Naive Bayes with α = 1 or class-balanced linear SVM with C = 1 on TF-IDF of 3–5 character n-grams within padded words. These have 20,615 and 50,000 features respectively. A dash in the byte column means no standalone program was measured.

No language model was called by training or prediction. A language model helped design and implement the study. There is no independently built human group, so the effect of that assistance is unknown.

## Which mistakes changed?

The matrix rows are actual labels. Columns are predictions. [All per-class scores and confusion matrices](results/held-out.json) are available as aggregate data.

| Model · Actual | friendly | neutral | hostile | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tone · friendly | 173 | 661 | 8 | 0.564 | 0.205 | 0.301 |
| tone · neutral | 109 | 505 | 22 | 0.379 | 0.794 | 0.513 |
| tone · hostile | 25 | 165 | 9 | 0.231 | 0.045 | 0.076 |
| ridge-word · friendly | 529 | 271 | 42 | 0.602 | 0.628 | 0.615 |
| ridge-word · neutral | 299 | 286 | 51 | 0.438 | 0.450 | 0.444 |
| ridge-word · hostile | 51 | 96 | 52 | 0.359 | 0.261 | 0.302 |

The [word model](frozen/ridge_word.py) labels both `Thank you!` and `I hate you.` neutral. It labels empty input friendly because the zero score lies above −6. It cannot distinguish word permutations. The [character model](frozen/ridge_char.py) preserves local order inside trigrams, with no representation of who addressed whom.

## Removing components of Tone

| Change | Macro-F1 | Δ vs Tone | Paired 95% interval | Changed | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no-quote-mask | 0.301 | +0.0040 | [-0.0003, 0.0113] | 10 | 5 | 3 |
| no-negation-mask | 0.301 | +0.0038 | [-0.0001, 0.0084] | 8 | 4 | 2 |
| no-addressee | 0.293 | -0.0036 | [-0.0129, 0.0029] | 13 | 7 | 3 |
| no-additions | 0.277 | -0.0201 | [-0.0414, 0.0004] | 81 | 35 | 34 |
| original-seeds | 0.276 | -0.0206 | [-0.0415, -0.0008] | 77 | 33 | 34 |
| only-additions | 0.230 | -0.0672 | [-0.0897, -0.0461] | 269 | 97 | 147 |

[Ablations](rules.py) leave weights and thresholds unchanged. Rows remove quote masking, negation masking or the −1 addressee group. The fourth row keeps only the 53 original cues still in Tone. The fifth restores all 54 seeds, including `a fool` pruned when `fool` was added. The last keeps only the 35 additions. A prediction can change between two wrong labels. A component's effect depends on which others remain. Masking changed very few predictions, and both intervals cross zero.

## Sensitivity to labels and sampling

| Evaluation | Replies | Hostile | Tone | Greedy 150 B | Word ridge | Char SVM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ±1 | 1677 | 199 | 0.297 | 0.422 | 0.454 | 0.452 |
| Official subset · ±1 | 526 | 61 | 0.291 | 0.392 | 0.427 | 0.436 |
| ±0.5 | 1677 | 310 | 0.228 | 0.418 | 0.423 | 0.431 |
| ±2 | 1677 | 66 | 0.365 | 0.344 | 0.363 | 0.346 |

Cells after the counts show macro-F1. No model was reselected. The official subset uses the source's `resampled` flag. At ±2, neutral becomes much more frequent and Tone narrowly passes the word model. A single threshold cannot establish a stable ranking or generalization to other forums. Any further tuning on this result is exploratory. A new confirmatory evaluation needs an untouched sample.

[Follow-up on a different domain · News comment hostility](TRANSFER.md)

## Paired sentence diagnostics

[36 authored pairs](contrasts.tsv) were frozen at `b2ff336` after the predictors were built. These are AI-assisted probes of intended behavior. They have no independent human votes, and sarcasm or scope may be disputed. A pair passes only if both sentences receive the intended labels. Each family contains six pairs. Repetition preserves the intended label. The other families change it.

| Program | Target swap | Negation | Attribution | Word sense | Sarcasm | Repetition | Pairs / 36 | Replies / 72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 28 |
| Micro | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 27 |
| Tone | 0 | 0 | 0 | 3 | 0 | 5 | 8 | 39 |
| Word ridge | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 17 |
| Character ridge | 1 | 0 | 1 | 0 | 0 | 1 | 3 | 23 |

“I admire you and despise Pat.” and “I admire Pat and despise you.” have identical word counts. Any classifier using only that representation must give both the same answer. Nine pairs have identical token counts and different labels, which limits such a classifier to at most 27 of 36 pairs even with perfect weights.

Run `python3 -m benchmarks.contrasts` for all standalone controls or `python3 -m benchmarks.contrasts --misses tone` to inspect individual errors. The cases are public now. Improvements on them are exploratory.

[Position experiment · Swapping the target](POSITION.md)

## What was fixed

The [plan](PROTOCOL.md) was committed at `27dba85`. The [development results](results/development.json), model settings and [standalone controls](frozen) were committed at `39251c8` before evaluating the held-out discussions. This is a repository record. No external registration or independent replication took place.

The source is [FourForums in IAC v1](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1). [Walker et al. (2012)](https://aclanthology.org/L12-1643/) collected human judgments of the respondent's attitude. Annotators saw the exchange while the programs get only the reply. We use the direction in [the authors' code](https://github.com/sl-m-lab/Internet-Argument-Corpus/blob/95e3d0dc188220935016320ef3da5936a6508a2a/v1/code/lrec2012.py#L51). Mean scores of +1 or above map to friendly, −1 or below to hostile, and all intermediate scores to neutral. A middle mean may reflect disagreement. These are derived labels. The original annotators did not choose among our three categories.

Of 10,001 pairs, 21 lacked a rating, one normalized to an empty string, 24 matched prior data and 57 were later duplicates. We kept 6,157 replies in 1,127 training discussions and 2,064 replies in 348 development discussions. The [loader](../benchmarks/iac.py) assigns entire discussions using a deterministic hash. Authors may recur. The duplicate check cannot exclude paraphrases. The corpus oversampled certain discourse markers.

## How to reproduce

Run from the repository root. The original environment used Python 3.13.7. Training needs the [pinned packages](requirements.txt). The five [exported files](frozen) run alone using the Python standard library.

```sh
work=$(mktemp -d)
python3.13 -m venv "$work/env"
py="$work/env/bin/python"
"$py" -m pip install -r research/requirements.txt
"$py" -m research.download "$work/data"
"$py" -m benchmarks.iac "$work/data"
"$py" -m research.study "$work/data" --output "$work/dev.json" --export "$work/models"
"$py" -m research.study "$work/data" --freeze research/results/development.json --output "$work/test.json"
"$py" -m unittest discover -s tests
```

The second study command rebuilds the models and checks input hashes, selected parameters, generated programs and development predictions before enabling test scoring. Use the committed freeze. Reproducing this result does not create a fresh test. Numerical libraries or different compression implementations can change hashes. A mismatch aborts the test step.

The default download checks three CSVs. It uses [17 cached digests of overlapping texts](../benchmarks/iac_overlap.json) to remove 24 rows. To recheck that intersection and the historical proxy totals, run the following optional commands. If Figshare rejects a direct download, place the two original TSVs from [the Wikimedia release](https://doi.org/10.6084/m9.figshare.4054689.v6) in `$work/data` and rerun. Downloads and cached copies are checksum-verified.

```sh
"$py" -m research.download "$work/data" --with-proxies
"$py" -m benchmarks.iac "$work/data" --verify-overlap
"$py" -m benchmarks.compact "$work/data" --json "$work/proxies.json"
```
