# Frozen evaluation plan · IAC v1

English | [简体中文](PROTOCOL-zh_CN.md)

This repository plan precedes inspecting model scores on the Internet Argument Corpus (IAC). It is not an external registration. The starting point is commit `c293f82`. Keep all shipped predictors unchanged for the comparison. A language model assisted with writing the programs and this protocol. No causal benefit of that assistance is being tested.

## Question

How well do the byte-limited rules distinguish a friendly, neutral or hostile **attitude toward another participant**, compared with constant predictions, fixed lexicons and classical learning? The original 77 project examples were used repeatedly. Treat them as regression tests. Do not use the binary attack or politeness results to estimate three-class accuracy.

## Data and scope

Use the [IAC v1 release](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1), FourForums quote–response annotations. Join metadata, averages and resampling flags by discussion ID and key. Predict from the response alone, with no quote, topic, author, annotation or discussion features. Annotators saw conversational context. This mismatch may hurt performance.

The [original study](https://aclanthology.org/L12-1643/) collected human judgments on an 11-point scale. It oversampled discourse markers. Follow the negative direction of [the authors' scoring code](https://github.com/sl-m-lab/Internet-Argument-Corpus/blob/95e3d0dc188220935016320ef3da5936a6508a2a/v1/code/lrec2012.py#L51). Map mean `nicenasty` ≥ 1 to friendly, ≤ −1 to hostile, and the open interval between them to neutral. These are derived classes. A middle average can reflect disagreement. The source did not collect our three nominal labels. Include only finite ratings within the scale. Never infer missing labels.

Normalize for duplicate screening only using Unicode NFKC, case folding, and space-joined runs of letters or digits. Exclude empty keys and matches to all six earlier TSVs, the English Wikipedia attack comments and both Stanford politeness corpora. For duplicate responses keep the first by lexicographic (discussion ID, key), independent of score. All items in one discussion receive the same split. SHA-256 of UTF-8 `iac-v1:` followed by the discussion ID as stored, first eight hex digits modulo ten, gives train 0–5, development 6–7, test 8–9. No author split or semantic deduplication is claimed.

## Comparisons

- Frozen predictors: reference combined default, 997 B, 364 B and 154 B. Include always-neutral and the training majority. Add fixed, author-specified lexicons under the same three source-byte ceilings. They were written with AI assistance, not by an independent human panel. Count complete UTF-8 source including imports, data and line endings. Do not pad files.
- Fit ordinary word multinomial Naive Bayes and a class-balanced character TF-IDF linear SVM on training responses. Report them separately as unrestricted models. Include a compact statistical control with rules selected from IAC training text, without calls to a language model or the project's vocabulary. Use development macro-F1 only for model selection or ties. This is a data-adapted control. It has seen labeled examples in this domain, unlike the shipped models.
- Ablate the 997 B rules with fixed weights. Remove quote masking, negation masking, the addressee group and the automatic additions separately. Also report the fixed seeds alone and their complement. No retuning. The contribution of a group is conditional on the remaining rules.
- For the historical binary evaluations, show the earlier dedicated attack and politeness modes on their own targets. Do not force a binary output into the three-way comparison.

## Reporting and stopping rule

Primary statistic: unweighted mean F1 over the three classes with undefined F1 set to zero. Include class counts, accuracy, per-class precision, recall and F1, and confusion matrices with true classes in rows. Use 2,000 paired discussion-level bootstrap replicates with seed 20261229 for 95% percentile intervals on macro-F1 and differences to the 997 B predictor. Intervals describe sampling variation, not repeated model selection or population representativeness. No significance or novelty claim.

Keep test outcomes hidden until the model code, settings and selected variants are committed. Score the full held-out split once with the frozen selection. Report the official resampled subset and thresholds ±0.5 and ±2 as sensitivity checks, without reselection. Subsequent changes against this split are exploratory and require a different untouched corpus for a new confirmatory claim. Publish aggregate results, commands and limitations, without reposting forum messages.
