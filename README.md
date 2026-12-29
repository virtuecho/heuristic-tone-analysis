# heuristic-tone-analysis

English | [简体中文](./README-zh_CN.md)

Classify the tone of short English messages offline with a single Python file. Only the Python 3.9+ standard library is required. Licensed under [Apache 2.0](LICENSE).

## Quick start

Run this command from the repository root.

```sh
python3 src/tone.py "Please shut up."
```

```json
{"label": "hostile", "score": -1, "evidence": {"courtesy": "please", "attack": "shut up"}}
```

You can also call the classifier from Python.

```python
from src.tone import analyze

print(analyze("I disagree."))
```

## Scoring

The classifier normalizes case, apostrophes and whitespace, then uses regular expressions to find three types of cues. Each type counts once. The `evidence` field records the first qualifying match of each type.

| Cue | Example | Points |
| --- | --- | ---: |
| Courtesy | please | +2 |
| Pressure | hurry up | −1 |
| Attack | shut up | −3 |

“Please shut up.” scores 2 − 3 = −1, so the result is hostile. Positive scores mean friendly, negative scores mean hostile, and zero means neutral. No matches also yield neutral, as in “I’m sad.” and “I disagree.” Sadness and disagreement alone do not imply hostility. Scores are not probabilities.

## Reproduce the experiment

```sh
python3 -m discovery.search
python3 -m unittest discover -s tests
python3 -m benchmarks.evaluate
```

The first version fixes the three rule groups and searches only their weights. The search compares 125 combinations on 15 development examples. It maximizes macro-F1, breaks ties by accuracy, then prefers the smallest sum of absolute weights. It only prints the recommendation. The standalone [tone.py](src/tone.py) already includes the selected weights `(2, -1, -3)`.

Both TSV files contain English examples written for this project. Each line holds a label and text separated by a tab. Tune rules and weights only on the [development set](datasets/dev.tsv). Reserve the [test set](datasets/test.tsv) of six examples per class for evaluation. If test errors inform changes, use fresh examples for the next evaluation.

| Method | Test accuracy | Macro-F1 |
| --- | ---: | ---: |
| Always neutral | 33.3% | 0.167 |
| First version | 83.3% (15/18) | 0.837 |

The benchmark also reports source size in bytes, mean time per message over repeated runs, and peak memory allocations tracked by `tracemalloc` during one batch. The memory figure excludes interpreter startup and imports.

## Limitations

This small sample only checks the workflow. The classifier mistook the time reference in “Are we meeting right now?” for pressure. It missed the kindness in “That was very thoughtful of you.” and the hostility in “You clearly have no brain.” It handles limited forms of negation and struggles with sarcasm, quotations and conversational context. Only English is supported. A neutral result for Chinese or other languages is unreliable.

## Contributing

Maintain project documentation in both Chinese and English. Use English for code, comments, docstrings, commit messages and the command-line interface.
