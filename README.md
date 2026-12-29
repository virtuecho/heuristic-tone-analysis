# heuristic-tone-analysis

English | [简体中文](./README-zh_CN.md)

**One function, 997 bytes including weights.** Copy [src/tone.py](src/tone.py) anywhere and run it with Python 3.9+. It classifies short English messages offline using only the standard library.

```sh
python3 src/tone.py "Could you please shut up?"
# hostile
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

## 154-byte experiment

Run these commands at the repository root. Only the exported `nano.py` is needed for inference.

```sh
python3 -m discovery.micro nano.py --budget 154
python3 -c 'from nano import predict; print(predict("Please shut up."))'
```

The 154 bytes include the standard-library import, all matching terms, function, English labels and trailing newline. This version only exposes `predict(text)`, with no CLI. It checks two groups of English fragments, giving attack terms priority over friendly terms and defaulting to neutral. The patterns include offensive language. It ignores negation and quotation, and substring matches can misfire. It got 8 of the original 18 examples right. Export budgets below 364 bytes select this variant, with a minimum of 154 bytes.

## Optional 364-byte experiment

Export a standalone file offline from the project root. Choose an output path that does not already exist.

```sh
python3 -m discovery.micro micro.py
python3 -I -S micro.py "Please shut up."
```

The export keeps `predict(text)` and the CLI. Two readable English phrase groups score +1 and −2 and include offensive terms. Matching both yields hostile. The export skips negation and quotation handling. It classified 12 of 29 context examples correctly, compared with 24 for the default.

## Comparable results

The [earlier reference](EXPERIMENTS.md) has 13 functions and 9,705 bytes. Each row scores the default three-way predictions against one binary target using F1.

| Prediction and target | Comments | 9,705 B | 997 B | 364 B | 154 B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hostile vs any attack · Wikimedia | 22,991 | 0.631 | 0.656 | 0.616 | 0.589 |
| Hostile vs recipient attack · Wikimedia | 22,991 | 0.631 | 0.615 | 0.593 | 0.558 |
| Friendly vs polite · Wikipedia | 874 | 0.583 | 0.563 | 0.535 | 0.461 |
| Friendly vs polite · Stack Exchange | 6,603 | 0.327 | 0.334 | 0.301 | 0.239 |

Compared with the preceding 1,018-byte model, any-attack recall rose from 48.8% to 54.6% and precision fell from 82.4% to 82.2%. These reused datasets serve as regression checks. The proxy metrics do not measure overall three-way accuracy.

**API change.** `predict(text)` returns a label string. For the earlier JSON output, `analyze`, `--explain`, `--attack` or `--politeness`, use [benchmarks/reference.py](benchmarks/reference.py).

## Verify and rebuild

From the repository root, run the offline tests and local benchmark.

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.evaluate
```

Optional reproduction requires the public datasets below. The search uses the cached cue vocabulary in the reference implementation and the training and development splits. The final command compares the four bundled versions. Temporary data files are unnecessary for inference.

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
