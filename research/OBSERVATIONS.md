# Which parts of a reply should the model count?

English | [简体中文](OBSERVATIONS-zh_CN.md) · [Research summary](HISTORY.md) · [Earlier vector tables](VECTORS.md)

## Evaluation

Each study uses the same 6,157 IAC training replies and 1,127 discussions as the [earlier comparisons](VECTORS.md). In each of five rotations, fit on three groups, select on one, then predict the remaining group. Verify exported predictions in isolated Python. The 1,024-byte limit includes the weights, both scores, CLI and training entry point. The reference refits the length-floor procedure in every rotation. The historical test, local validation and reader study stay outside these comparisons.

Pool the five sets of predictions before computing macro F1. Report short replies separately (at most ten whitespace-separated words, 797 replies including 90 hostile). Use 2,000 paired discussion resamples for descriptive 95% intervals. These do not cover model selection, refitting or repeated comparisons on this domain.

## Counting words and punctuation

[Justo et al.](https://www.sciencedirect.com/science/article/abs/pii/S0950705114002226) studied surface cues for nastiness. [Wang and Manning](https://aclanthology.org/P12-2018/) compared binary and count features on other text classification tasks. We test whether preserving punctuation and limiting repetition affect this three-class decision.

Hold the [tagged model](VECTORS.md) settings fixed. Use balanced ridge with α = 256, a shared 16-entry vector table, evidence gain 0.5 and direction-based ranking. Choose 40, 64 or 80 lexical IDs and the original three length options on inner macro F1. Cross three choices.

- Trim edge punctuation or split each of the same punctuation characters into its own token, including inside words.
- Count every occurrence or count each distinct ID once per reply. Different IDs can share a vector.
- Use single tokens alone or add adjacent ordered pairs with a separate type bit.

The primary comparison is split versus trimmed tokens with pairs and binary counts. Measure both the overall macro F1 difference and short hostile detections with false alarms. The denominator and short group always use the original whitespace word count.
