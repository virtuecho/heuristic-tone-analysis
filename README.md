# heuristic-tone-analysis

English | [简体中文](./README-zh_CN.md)

A **byte-budget experiment in English lexical rules**. The predictors match strings or combine weighted phrase groups. Bytes measure the source plus its vocabulary. This experiment establishes neither language understanding nor a new NLP algorithm. A language model assisted with coding. Its independent contribution has not been measured.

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
python3 -m benchmarks.evaluate
```

Optional reproduction requires the public datasets below. The search uses the cached cue vocabulary in the reference implementation and the training and development splits. The final command compares defaults, lexicons and specialist modes. Temporary data files are unnecessary for inference.

```sh
data=$(mktemp -d)
for name in wikipedia-politeness-corpus stack-exchange-politeness-corpus; do
  curl -fsSL --proto '=https' "https://zissou.infosci.cornell.edu/convokit/datasets/$name/$name.zip" -o "$data/$name.zip"
done
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554634 -o "$data/attack_annotated_comments.tsv"
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554637 -o "$data/attack_annotations.tsv"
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
