# heuristic-tone-analysis

English | [简体中文](./README-zh_CN.md)

[`src/tone.py`](src/tone.py) is the only public program. It labels English messages `friendly`, `neutral` or `hostile`. Its 1,024 UTF-8 bytes include prediction code, the compressed vocabulary and the command-line entry point. Training uses other files in this repository. The byte count excludes the interpreter, training code, datasets and checkpoints.

The current predictor uses weighted lexical rules. It detected only 9 of 199 hostile replies in the [forum evaluation](research/README.md). Do not rely on it to moderate people. The local trainer explores numeric alternatives without calling a language model.

## Predict

Run these commands from the repository root. For offline prediction you can copy `tone.py` alone and use Python 3.9+ with its standard library.

```sh
python3 src/tone.py "Please shut up."
```

```python
from src.tone import predict

predict("Thank you!")          # friendly
predict("I disagree.")         # neutral
predict("Please shut up.")     # hostile
```

## Start or resume local training

**On a prepared machine, run just this command.** It keeps searching until you stop it. Keep the terminal open and the machine awake.

```sh
python3 src/tone.py --train
```

**First use on a new clone** requires Python 3.13 with venv, curl and internet access. Run the following once to install the [training dependencies](research/requirements.txt) under `.tone/env` and verify three public IAC files under `.tone/data`. Setup exits without starting training. Then use the command above. No API key, AI agent or network connection is needed during training.

```sh
python3.13 src/tone.py --train --setup
```

- **Save and stop.** Each completed round atomically replaces `.tone/run/checkpoint.json`. Press Ctrl+C to stop. The last finished round is safe and an interrupted round is retried. Start again with the same command to resume.
- **Check progress.** In another terminal run the first command below. The other two commands are optional alternatives to an unlimited run. They add 50 rounds or run for about 60 minutes, stopping at a round boundary.
- **Keep the best.** The checkpoint stores the best numeric weights, expression, thresholds, validation metrics and recent search state. A higher validation macro-F1 wins. Equal scores favor fewer bytes. The score can plateau. Repeated selection on validation data can overfit.
- **Review later.** Training never overwrites `tone.py`, writes another predictor file, commits changes or contacts an agent. When ready, ask for a review of `.tone/run/checkpoint.json` and an update to the same `src/tone.py`. The checkpoint is ignored by Git. Back it up before deleting `.tone` or moving machines.

```sh
python3 src/tone.py --train --status
python3 src/tone.py --train --rounds 50
python3 src/tone.py --train --minutes 60
```

Only one process may write a run directory. For a separate experiment, add `--run-dir .tone/another-run` consistently, including when checking status. If the data, seed, budget or model encoding changes incompatibly, use a new directory. For custom data use `--data DIR` with headerless UTF-8 `train.tsv`, `search.tsv` and `dev.tsv` files. Each row contains a lowercase label, a tab and a message. Each file must cover all three labels, without duplicate normalized text within or across files.

### What each round does

1. The [trainer](discovery/train.py) splits the original IAC training discussions into 4,837 fitting and 1,320 search replies. It holds the original 2,064 development replies for choosing the saved winner. No historical test replies or reader-study data enter training.
2. The [search engine](discovery/frontier/engine.py) varies character or word hashes, bucket counts, pooling and regression strength. It fits numerical weights, tries 2-, 4- and 8-bit quantization, and mutates integer expressions combining the learned score with text statistics. The search set chooses formulas, cuts and parents.
3. A complete program must fit in 1,024 bytes including its CLI. An isolated standard-library process verifies the search score before validation. The [research plan](research/FRONTIER-PLAN.md) distinguishes this ongoing search from a separate cross-validation study. Neither the trainer nor its best validation score proves discovery of a new algorithm.

## Current prediction rules

The Base85 string holds 88 compressed cues. After masking paired double quotes and some negations, the classifier matches whole words. Stems of at least three letters can take common endings, so `clown` matches `clowns`. The zero-based group index minus six is the weight. **Each distinct weight counts once.** Scores of 2 or more are friendly, −3 or less are hostile, and the rest are neutral.

- In “Could you please shut up?”, `could` and `please` share +3. Adding −1 for `you` and −6 for `shut up` gives −4.
- In “You are stupid.”, −1 for `you` and −2 for `stupid` give −3. Neither is enough alone. Co-occurrence can still mislead the classifier, as in “You found a stupid bug.”

The [search](discovery/compact.py) starts with 54 fixed cues, selects integer weights by training loss and removes redundant phrases within each group. It ranks candidates by the sum of three development F1 scores under a 1,000-byte whole-file budget. Seed rules and vocabulary include manual choices.

## Three-class evaluation on forum replies

The tables below refer to [archived baselines](benchmarks/legacy). The 997-byte version uses the same prediction rules as the current file. Its size predates the training entry point. Old programs are research controls only.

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

## Offline verification

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.threeway
```

## Data and license

The model contains derived phrase groups. The code uses [Apache 2.0](LICENSE). Keep documentation bilingual and use English for code, CLI and commits.

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Walker et al. (LREC 2012), [Internet Argument Corpus](https://aclanthology.org/L12-1643/) · [FourForums v1](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1)
