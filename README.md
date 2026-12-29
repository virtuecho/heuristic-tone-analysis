# heuristic-tone-analysis

English | [简体中文](./README-zh_CN.md)

**One function, 1,018 bytes including weights.** Copy [src/tone.py](src/tone.py) anywhere and run it with Python 3.9+. It classifies short English messages offline using only the standard library.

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

The Base85 string holds 91 words and phrases compressed with zlib. A phrase's group index minus four gives its weight. After masking paired double quotes and simple negations, `predict` sums the **distinct matching weights**. Scores of 2 or more mean friendly, −2 or less mean hostile, and the rest mean neutral.

In “Could you please shut up?”, `could`, `could you` and `please` all contribute the same +2, counted once. `shut up` contributes −4. The total is −2. This keeps repeated courtesy from hiding a direct insult.

The [search](discovery/compact.py) starts with 50 fixed cues drawn from earlier rules and experiments. It selects 41 more with integer weights by reducing a training loss across attack, politeness and three-way examples. Candidate selection balances three development F1 scores under a 1,024-byte **whole-file** budget. The vocabulary and exclusions include manual choices.

## What compression costs

The [previous implementation](EXPERIMENTS.md) used 9,705 bytes and 13 functions. The new file is 89.5% smaller. Both columns below use the default three-way decision, evaluated against one binary target at a time.

| Target and dataset | Comments | Previous F1 | Compact F1 |
| --- | ---: | ---: | ---: |
| Hostile vs any attack · Wikimedia | 22,991 | 0.631 | 0.613 |
| Hostile vs recipient attack · Wikimedia | 22,991 | 0.631 | 0.589 |
| Friendly vs polite · Wikipedia | 874 | 0.583 | 0.564 |
| Friendly vs polite · Stack Exchange | 6,603 | 0.327 | 0.332 |

For any attack, precision rose from 78.8% to 82.4% while recall fell from 52.6% to 48.8%. The compact classifier misses about half the marked attacks. These previously evaluated sets are regression checks. The proxy labels cannot establish overall three-way accuracy. Sarcasm, quotations and unfamiliar phrasing remain difficult.

**API change.** `predict(text)` returns a label string. For the earlier JSON output, `analyze`, `--explain`, `--attack` or `--politeness`, use [benchmarks/reference.py](benchmarks/reference.py).

## Verify and rebuild

From the repository root, run the offline tests and local benchmark.

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.evaluate
```

Optional reproduction requires the public datasets below. The search uses the cached cue vocabulary in the reference implementation and the training and development splits. The final command compares the two committed versions. Temporary data files are unnecessary for inference.

```sh
data=$(mktemp -d)
for name in wikipedia-politeness-corpus stack-exchange-politeness-corpus; do
  curl -fsSL --proto '=https' "https://zissou.infosci.cornell.edu/convokit/datasets/$name/$name.zip" -o "$data/$name.zip"
done
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554634 -o "$data/attack_annotated_comments.tsv"
curl -fsSL --proto '=https' https://ndownloader.figshare.com/files/7554637 -o "$data/attack_annotations.tsv"
python3 -m discovery.compact "$data" "$data/tone.py" --budget 1024
python3 -I -S "$data/tone.py" "Thank you!"
python3 -m benchmarks.compact "$data"
```

## Data and license

The model contains derived phrase groups. The code uses [Apache 2.0](LICENSE). Keep documentation bilingual and use English for code, CLI and commits.

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
