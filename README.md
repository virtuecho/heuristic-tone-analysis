# heuristic-tone-analysis

English | [简体中文](./README-zh_CN.md)

Classify the tone of short English messages offline with a single Python file. Only the Python 3.9+ standard library is required. Licensed under [Apache 2.0](LICENSE).

[Try the experimental politeness model](#experiment-4)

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

The original two TSV files contain English examples written for this project. Each line holds a label and text separated by a tab. Tune rules and weights only on the [development set](datasets/dev.tsv). Reserve the [test set](datasets/test.tsv) of six examples per class for evaluation. If test errors inform changes, use fresh examples for the next evaluation.

| Method | Test accuracy | Macro-F1 |
| --- | ---: | ---: |
| Always neutral | 33.3% | 0.167 |
| First version | 83.3% (15/18) | 0.837 |

The benchmark also reports source size in bytes, mean time per message over repeated runs, and peak memory allocations tracked by `tracemalloc` during one batch. The memory figure excludes interpreter startup and imports.

## Limitations

This small sample only checks the workflow. The classifier mistook the time reference in “Are we meeting right now?” for pressure. It missed the kindness in “That was very thoughtful of you.” and the hostility in “You clearly have no brain.” It handles limited forms of negation and struggles with sarcasm, quotations and conversational context. Only English is supported. A neutral result for Chinese or other languages is unreliable.

## Experiment 2 · Learning phrases

Run `python3 -m discovery.phrases` to print the learned rules, scores and changed predictions. The standalone classifier is unchanged.

The learner counts sequences of one to four words in 48 original [training examples](datasets/train.tsv). A phrase must occur in at least two messages, all friendly or all hostile. When a longer phrase covers exactly the same messages, the learner drops the shorter fragment. This yielded 17 rules, including “kind of you” and “spare me”. The experiment applies them only to neutral predictions. Conflicting matches stay neutral.

| Evaluation set | Original accuracy | With phrases | Macro-F1 before → after |
| --- | ---: | ---: | ---: |
| Original test | 15/18 | 15/18 | 0.837 → 0.837 |
| [Challenge](datasets/challenge.tsv) | 13/30 | 19/30 | 0.385 → 0.648 |

The challenge uses new sentences written for this experiment, including training phrases in new contexts. It measures phrase reuse, not performance on real conversations. The fallback corrected nine predictions but introduced three false accusations of hostility involving a literal clown, quoted speech and negation. For example, “You're not a fool.” matched “a fool”. Keep both evaluation sets out of training.

## Experiment 3 · Learning context exceptions

Run `python3 -m discovery.context` to compare the three variants and list remaining errors. This experiment leaves the standalone classifier unchanged.

The [49 new training examples](datasets/context_train.tsv) include 24 friendly or hostile messages for phrase discovery and 25 neutral messages reserved for learning exceptions. New phrases must contain at least three words. The matcher uses the longest non-overlapping match at each position, yielding 27 rules in total.

Two candidate features are predefined for each match, the preceding word and whether paired double quotes enclose the match. A feature suppresses a vote if it appears in at least two distinct training messages and all are neutral. Across 97 training messages the learner selected quotation marks and four preceding words (`not`, `aren't`, `a`, `the`). Only the affected match loses its vote.

| Correct predictions | Experiment 2 | Expanded phrases | With exceptions |
| --- | ---: | ---: | ---: |
| Original test | 15/18 | 15/18 | 15/18 |
| Previous challenge | 19/30 | 19/30 | 22/30 |
| [New context test](datasets/context_test.tsv) | 15/29 | 16/29 | 24/29 |
| New context test macro-F1 | 0.508 | 0.486 | 0.828 |

The older sets are regression checks. The new examples were written for these contexts and reuse training phrases. One duplicate was removed before reporting scores. The exceptions miss unseen forms such as “isn't” and cannot override the original classifier when it flags quoted “shut up”. The phrase “take a hike” can still be mistaken for an insult on a hiking trip.

<a id="experiment-4"></a>

## Experiment 4 · English request politeness

```sh
python3 src/politeness.py --explain "Could you help me?"
```

The command runs offline with [108 learned cues](models/politeness.json) and no third-party dependencies. Here, `could` adds 259, `help` adds 313 and the final question mark subtracts 15. Each cue counts once. The total of 557 exceeds 225, so the answer is `polite`. Scores below −200 yield `impolite`. Other scores yield `neutral`. The markers `^` and `$` denote text boundaries.

**Scope.** This separate experiment predicts the Stanford Politeness Corpus `Binary` bands. For comparison only, the earlier classifiers' friendly, neutral and hostile outputs map to 1, 0 and −1. A blunt request can be rated impolite without being hostile. Keep using `src/tone.py` for the original task.

| Method | Wikipedia accuracy | Wikipedia macro-F1 | Stack Exchange accuracy | Stack Exchange macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Always neutral | 49.2% | 0.220 | 50.0% | 0.222 |
| Original | 55.5% | 0.408 | 48.7% | 0.312 |
| Experiment 3 | 55.7% | 0.416 | 48.7% | 0.320 |
| Learned cues | 57.9% | 0.553 | 48.6% | 0.404 |

The model recognized 55.3% of polite Wikipedia requests but only 18.1% on Stack Exchange. Its higher cross-domain macro-F1 comes with accuracy below the always-neutral baseline.

**Reproduce the results.** The training script uses Wikipedia only. A stable hash groups equivalent requests after normalizing case, apostrophes and whitespace (2,609 training, 870 development, 874 test). The search repeatedly fits the remaining label error with a one-, two- or three-token cue seen in at least five training messages. Development macro-F1 selects the number of steps and two thresholds. The benchmark checks the held-out Wikipedia requests and 6,603 Stack Exchange requests, excluding any normalized overlap with Wikipedia. Archive checksums are pinned. Only the learned weights and thresholds ship with the project. Run from the project root with Python 3.9+, curl and a Unix shell.

```sh
data=$(mktemp -d)
for name in wikipedia-politeness-corpus stack-exchange-politeness-corpus; do
  curl -fsSL --proto '=https' "https://zissou.infosci.cornell.edu/convokit/datasets/$name/$name.zip" -o "$data/$name.zip"
done
python3 -m discovery.politeness "$data" --export "$data/model.json"
cmp models/politeness.json "$data/model.json"
python3 -m benchmarks.politeness "$data" --model "$data/model.json"
```

**Data credit.** Stanford Politeness Corpus, Danescu-Niculescu-Mizil et al. (ACL 2013), via ConvoKit. Copyright © 2017–2020 The ConvoKit Developers. The model contains statistics derived from the Wikipedia portion. Source documentation and license links follow.

[Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### Does adjusting two thresholds help?

Run `python3 -m benchmarks.transfer "$data"` after the download above. This follow-up reuses Stack Exchange for exploratory ten-fold cross-validation. Normalized duplicates stay together. Each fold is tested once, with the next fold for calibration and the remaining eight for training from scratch. The recalibrated variant keeps the Wikipedia weights. Both adapted variants use the same development fold to maximize macro-F1.

| Variant | Accuracy | Macro-F1 | Polite recall |
| --- | ---: | ---: | ---: |
| Frozen Wikipedia model | 48.6% | 0.404 | 18.1% |
| Adjust thresholds only | 45.9% | 0.424 | 41.6% |
| Train on Stack Exchange | 46.5% | 0.428 | 33.7% |

These figures pool predictions across all 6,603 requests. Recalibration recovers more polite requests but reduces neutral recall from 72.0% to 56.6%. Neither variant replaces the bundled model. These are adaptation results on a previously evaluated corpus, separate from the cross-domain test above.

## Contributing

Maintain project documentation in both Chinese and English. Use English for code, comments, docstrings, commit messages and the command-line interface.
