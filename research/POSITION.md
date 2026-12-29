# What changes when the same words move?

English | [简体中文](POSITION-zh_CN.md) · [Main study](README.md)

A 622-byte [position model](frozen/position.py) distinguishes the two sentences below. It gives the wrong answer to a simple negation. Its scope is deliberately narrow.

```python
from research.frozen.position import predict

predict("I admire you and despise Pat.")  # friendly
predict("I admire Pat and despise you.")  # hostile
predict("I do not hate you.")             # hostile
```

The [original diagnostics](contrasts.tsv) included nine pairs with the same words and different intended labels. That motivated this follow-up. Its templates and vocabulary were designed with AI assistance. The model never learned the initial word meanings from forum comments.

## Controlled comparison

[The generator](role_pairs.py) supplies 45 words. Each of three grammatical categories (adjectives, nouns and verbs) contains five friendly, five neutral and five hostile descriptors. In each template, two slots describe different people. Swapping the descriptors changes the intended attitude toward `you` and preserves token counts. Each split has six templates and 450 pairs, with 300 individual replies per label. These are combinations of the same words. They are neither 450 independent observations nor tests of unseen vocabulary.

Training uses sentences such as “You are brilliant and Sam is cruel.” A new template with the same offset might say “You seem brilliant while Quinn seems cruel.” Another inserts a word, as in “You now seem brilliant while Kai seems cruel.” Both test groups change wording. Only the second changes the distance to the descriptor.

| Method | Source bytes | Training pairs | Same offset | Shifted by one word |
| --- | ---: | ---: | ---: | ---: |
| Sum of assigned polarities | — | 0/450 | 0/450 | 0/450 |
| Nearest descriptor, sum ties | — | 300/450 | 300/450 | 225/450 |
| Separate offset weights | 608 | 450/450 | 450/450 | 0/450 |
| Adjacent weights regularized together | 622 | 450/450 | 450/450 | 450/450 |
| Directional rules, written after scoring | 500 | 450/450 | 450/450 | 450/450 |

Both sentences must be right. The [500-byte rule](../benchmarks/fixed/directional.py) uses verb lists on the left and nominal or adjectival lists on the right. It was written after the other results were observed. This simple solution highlights how strongly the benchmark rewards the grammar used to generate it. The two unbudgeted controls use the supplied word polarities directly.

## What the numbers encode

The [fitter](position.py) uses a separate coordinate for each word and each of the four positions on either side of `you`. It fits targets +1, 0 and −1 by minimizing squared error plus the sum of squared weights. The smoothed variant also adds four times the sum of squared differences between adjacent coefficients for the same word on the same side. The penalty shares evidence between neighboring positions. The unsmoothed fit assigns zero to unseen offsets.

Multiply each weight by four, round it, clip to [−4, 4], and store each surviving row as digits shifted by four. A middle padding digit simplifies indexing. The compressed table contains 30 words with six distinct weight patterns. For `admire` the stored digits `456744444` give +3 immediately before `you` and zero after it. Sum all matching contributions around each `you`. Scores above +1 are friendly, below −1 hostile, otherwise neutral.

## Where it fails

The 622-byte model passes 9 of the 36 earlier diagnostic pairs. The directional rule passes 10. Both saw their task designed around those public examples. This is exploratory. On 6,157 **training** replies from IAC, the positional model predicted neutral 6,107 times, with macro-F1 0.192. The directional rule did so 6,134 times (0.187) and Tone 4,938 times (0.301). This is a coverage check, and neither held-out study was rerun. The positional model cannot score text lacking `you`, ignores words beyond four positions, and has no representation of negation, quotations or irony.

## Reproduction

From the project root, use [the study environment](README.md). Omit `--iac` to run the synthetic comparison without downloading data. The standalone model itself needs only the Python standard library.

```sh
"$py" -m research.position --export "$work/position" --iac "$work/data"
cmp "$work/position/smooth.py" research/frozen/position.py
```
