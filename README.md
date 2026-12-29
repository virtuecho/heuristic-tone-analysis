# heuristic-tone-analysis

English | [简体中文](./README-zh_CN.md)

How far do **English keyword rules** go in 154 to 997 bytes? The three shipped programs match substrings, words or weighted phrase groups. Source bytes include the vocabulary and runtime code. A language model helped write the code. The experiment does not establish a new algorithm, semantic understanding or a benefit from using a language model.

**The 997-byte program found only 9 of 199 hostile replies** on the [external forum evaluation](research/README.md). It is a code-size experiment. Do not use its labels to moderate people.

**Start with [src/tone.py](src/tone.py).** All three versions are ready to use in `src/`. Copy any one file to classify short English messages offline with Python 3.9+. Each provides `predict(text)` and needs no export, training or third-party packages.

| File | Size with weights | Use | CLI |
| --- | ---: | --- | --- |
| [tone.py](src/tone.py) | 997 bytes | Default, handles some negations and quotations | Yes |
| [micro.py](src/micro.py) | 364 bytes | Whole words and phrases | Yes |
| [nano.py](src/nano.py) | 154 bytes | Minimal substring matching | Import only |

Run any command below from the repository root. Each prints `hostile`.

```sh
python3 src/tone.py "Please shut up."
python3 src/micro.py "Please shut up."
python3 -c 'from src.nano import predict; print(predict("Please shut up."))'
```

```python
from src.tone import predict

predict("Thank you!")          # friendly
predict("I disagree.")         # neutral
predict("Please shut up.")     # hostile
```

## How it works

The Base85 string holds 88 compressed cues. After masking paired double quotes and some negations, the classifier matches whole words. Stems of at least three letters can take common endings, so `clown` matches `clowns`. The zero-based group index minus six is the weight. **Each distinct weight counts once.** Scores of 2 or more are friendly, −3 or less are hostile, and the rest are neutral.

- In “Could you please shut up?”, `could` and `please` share +3. Adding −1 for `you` and −6 for `shut up` gives −4.
- In “You are stupid.”, −1 for `you` and −2 for `stupid` give −3. Neither is enough alone. Co-occurrence can still mislead the classifier, as in “You found a stupid bug.”

The [search](discovery/compact.py) starts with 54 fixed cues, selects integer weights by training loss and removes redundant phrases within each group. It ranks candidates by the sum of three development F1 scores under a 1,000-byte whole-file budget. Seed rules and vocabulary include manual choices.

## Using the smaller versions

In the Python example, change the import to `from src.micro import predict` or `from src.nano import predict`. If you copied just `nano.py` next to your script, use `from nano import predict`.

Both smaller files contain offensive English terms and skip negation and quotation handling. In `micro.py`, the two groups score +1 and −2, so matching both yields hostile. In `nano.py`, attack fragments take priority over friendly fragments, with neutral as the fallback. Substring matches can misfire.

## Three-class evaluation on forum replies

On 1,677 held-out replies from 328 FourForums discussions, the ground truth comes from human attitude scores converted to three bands. Annotators saw context. Programs saw only the reply. Macro-F1 gives equal weight to all three classes. The last column counts correct hostile predictions out of 199.

| Method | IAC training | Source bytes | Macro-F1 | Accuracy | Hostile found |
| --- | --- | ---: | ---: | ---: | ---: |
| Training majority | Yes | — | 0.223 | 50.2% | 0 |
| Fixed lexicon | No | 154 | 0.269 | 38.9% | 13 |
| Nano | No | 154 | 0.222 | 38.9% | 1 |
| Micro | No | 364 | 0.256 | 39.7% | 3 |
| Tone | No | 997 | 0.297 | 41.0% | 9 |
| Greedy word rules | Yes | 150 | 0.422 | 46.8% | 75 |
| Quantized word ridge | Yes | 631 | 0.454 | 51.7% | 52 |
| Word Naive Bayes | Yes | — | 0.390 | 54.3% | 7 |
| Character SVM | Yes | — | 0.452 | 53.0% | 54 |

The 631-byte [numeric predictor](research/frozen/ridge_word.py) learns 512 signed weights. It missed 147 hostile replies and flagged 93 others incorrectly. Its score and the SVM's are close. Changing the label thresholds changes the ranking. The trained models have an in-domain advantage. See the [full comparison, uncertainty, ablations and reproduction steps](research/README.md).

**Transfer to news comments.** On [4,413 UCC comments](research/TRANSFER.md), Tone caught 17 of 108 hostile comments with 103 false alarms (hostile F1 0.149). Word ridge caught 30 with 272 false alarms (0.146). The UCC target is binary and refers to the entire comment.

A [622-byte follow-up](research/POSITION.md) can distinguish who receives praise in a narrow set of sentence patterns. A 500-byte hand-coded control also passes those synthetic tests.

[Direct three-class annotation](research/BLIND.md) has a fixed sample of 150 new comments. Independent reader labels are still pending.

## Three-class regression checks

These metrics pool confusion matrices across 18, 30 and 29 project-written examples. All 77 were reused in development. The fixed lexicons use the same source-byte ceilings. They were written with AI assistance and frozen before scoring, without a search against these results. They do not represent independent human experts.

| Method | Source bytes | Macro-F1 | Accuracy |
| --- | ---: | ---: | ---: |
| Always neutral (also training majority) | — | 0.168 | 33.8% |
| Fixed lexicon | 154 | 0.329 | 41.6% |
| Nano | 154 | 0.357 | 42.9% |
| Fixed lexicon | 360 | 0.439 | 48.1% |
| Micro | 364 | 0.374 | 44.2% |
| Fixed lexicon | 888 | 0.645 | 64.9% |
| Tone | 997 | 0.822 | 81.8% |
| Reference | 9,705 | 0.823 | 81.8% |

Run `python3 -m benchmarks.threeway` for split-level results. The [fixed lexicons](benchmarks/fixed) are included. These regression scores cannot establish cross-domain generalization.

## Secondary metrics · Binary attack and politeness proxies

Each cell is a binary F1 score. The [reference](EXPERIMENTS.md) specialist column uses the attack or politeness mode for its own task. The other columns treat hostile or friendly as the positive prediction.

| Prediction and target | Comments | Specialist | Reference default | 997 B | 364 B | 154 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hostile vs any attack · Wikimedia | 22,991 | 0.751 | 0.631 | 0.656 | 0.616 | 0.589 |
| Hostile vs recipient attack · Wikimedia | 22,991 | 0.682 | 0.631 | 0.615 | 0.593 | 0.558 |
| Friendly vs polite · Wikipedia | 874 | 0.576 | 0.583 | 0.563 | 0.535 | 0.461 |
| Friendly vs polite · Stack Exchange | 6,603 | 0.253 | 0.327 | 0.334 | 0.301 | 0.239 |

Of 2,721 comments labeled as attacks, the 997-byte predictor missed 1,236 (45.4%) and raised 322 false alarms. The dedicated attack mode missed 739 and raised 577 false alarms. These reused binary datasets cannot measure three-class accuracy. See [counts and metrics for all methods](research/results/proxies.json).

**API change.** `predict(text)` returns a label string. For the earlier JSON output, `analyze`, `--explain`, `--attack` or `--politeness`, use [benchmarks/reference.py](benchmarks/reference.py).

## Verify and rebuild

From the repository root, run the offline tests and local benchmark.

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.threeway
```

Optional reproduction uses the public datasets below. See the [download instructions](research/README.md) if Figshare rejects a request. The search uses the cached cue vocabulary in the reference implementation and the training and development splits. The final command compares defaults, lexicons and specialist modes. Temporary data files are unnecessary for inference.

```sh
data=$(mktemp -d)
python3 -m research.download "$data" --with-proxies
python3 -m discovery.compact "$data" "$data/tone.py" --budget 1000
python3 -I -S "$data/tone.py" "Thank you!"
python3 -m discovery.micro "$data/micro.py" --train "$data"
python3 -m discovery.micro "$data/nano.py" --budget 154 --train "$data"
python3 -m benchmarks.compact "$data"
```

## Data and license

The model contains derived phrase groups. The code uses [Apache 2.0](LICENSE). Keep documentation bilingual and use English for code, CLI and commits.

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Walker et al. (LREC 2012), [Internet Argument Corpus](https://aclanthology.org/L12-1643/) · [FourForums v1](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1)
