# heuristic-tone-analysis

English | [简体中文](./README-zh_CN.md)

## About the project

heuristic-tone-analysis is an offline tone classifier for English replies. Given a single reply, it predicts `friendly`, `neutral`, or `hostile` using only the text of that reply.

The project explores how well a classifier can recognize tone when the entire program must fit in **1,024 bytes**. The current [`src/tone.py`](src/tone.py) fits 375 byte-trigram weights and 24 word weights, their decoder, the scoring formula and the command-line interface into **902 UTF-8 bytes**. This count excludes the Python interpreter, training tools, data and checkpoints.

The repository includes a trained model, so you can make predictions immediately. You can also run a local search for better weights and scoring formulas. Training saves results to a checkpoint and leaves `src/tone.py` unchanged.

**Limitations** The model labels “Great job.” friendly but “Thank you!” hostile. Use it to experiment with small classifiers. Do not use it to moderate people.

## Quick start

Open a terminal in the repository root and choose your platform. **For prediction only, stop after step 1.** Start at step 2 for first-time training, or skip to step 3 if setup is complete.

- **Prediction** requires Python 3.9+ and its standard library. You can copy `src/tone.py` alone for offline use.
- **Training** requires Python 3.12 or later, venv and curl. We recommend 64-bit Python 3.13. Git ignores `.tone/`, so run `--setup` before training on a fresh clone. It creates `.tone/env`, installs the [training dependencies](research/requirements.txt), downloads three IAC files to `.tone/data`, verifies them and exits. Only setup needs internet access.

### Windows (PowerShell)

#### 1. Predict the tone of a reply

The expected output is `friendly`.

Choose one option below. If `py` is missing or `python` and `python3` point to Microsoft Store aliases, you can use the Python interpreter bundled with Codex without changing `PATH`.

**Use Python bundled with Codex**

These commands apply when Codex stores Python at the path shown below. Prediction and progress checks worked with Python 3.12.16. Full training on that version remains unverified.

```powershell
& "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" src\tone.py "Great job."
```

**Use the Windows Python launcher (`py`)**

```powershell
py -3 src\tone.py "Great job."
```

#### 2. Set up training once

Choose one command based on the Python interpreter available to you.

**Codex**

```powershell
& "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" src\tone.py --train --setup
```

**Windows Python Launcher (`py`)**

```powershell
py -3.13 src\tone.py --train --setup
```

#### 3. Start or resume training

Once you see `Local setup complete`, run the command below. Training continues until you stop it.

```powershell
.\.tone\env\Scripts\python.exe src\tone.py --train
```

#### 4. Check progress and stop training

Check progress from a second terminal in the repository root. Press `Ctrl+C` in the training terminal to stop. Repeat step 3 to resume.

```powershell
.\.tone\env\Scripts\python.exe src\tone.py --train --status
```

### macOS / Linux

#### 1. Predict the tone of a reply

The expected output is `friendly`.

```sh
python3 src/tone.py "Great job."
```

#### 2. Set up training once

```sh
python3.13 src/tone.py --train --setup
```

#### 3. Start or resume training

Once you see `Local setup complete`, run the command below. Training continues until you stop it.

```sh
python3 src/tone.py --train
```

#### 4. Check progress and stop training

Check progress from a second terminal in the repository root. Press `Ctrl+C` in the training terminal to stop. Repeat step 3 to resume.

```sh
python3 src/tone.py --train --status
```

## Python API (all platforms)

```python
from src.tone import predict

predict("Great job.")              # friendly
predict("Can we meet tomorrow?")  # neutral
predict("You are an idiot!")      # hostile
```

## Training options (all platforms)

Training runs until you press Ctrl+C. Keep the terminal open and the machine awake. If you see `Setup required`, rerun the setup command for your platform. Training requires no API key or AI agent.

**CPU use.** The trainer automatically uses one search process per logical CPU available to Python on this machine. A run with fewer rounds uses at most one worker per requested round. Only the coordinator writes the checkpoint. No GPU is required or used.

For a quieter run or lower memory use, set a limit. Use `--workers 1` for serial training. You can stop with Ctrl+C and change the worker count on resume without resetting progress. Omit the option to use all available CPUs again.

Append options to your platform’s training command. Use `--workers 4` to limit training to four processes. Use `--rounds 50` for 50 additional rounds or `--minutes 60` for about an hour. Training stops at a round boundary.

- **Save and stop.** The coordinator saves rounds in order by atomically replacing `.tone/run/checkpoint.json`. Press Ctrl+C to stop. Workers may take a moment to exit. Resume starts after the last saved round and repeats any unsaved work.
- **Keep the best.** The checkpoint stores the best numeric weights, expression, thresholds, validation metrics and recent search state. A higher validation macro-F1 wins. Equal scores favor fewer bytes. The score can plateau. The progress field `rounds_since_best` counts completed rounds since the last improvement. Repeated selection on validation data can overfit.
- **Inspect progress.** `--status` also reports whether the saved winner matches the local `src/tone.py` byte for byte, how many hostile validation replies it found and its false alarms. After resuming with this version, it shows feasible rounds, mean and best validation macro-F1 per search method. Counts start at the printed round. These descriptive averages cover different proposals and never affect selection. Only one winning recipe is stored.
- **Review later.** Training never overwrites `tone.py`, writes another predictor file, commits changes or contacts an agent. When ready, ask for a review of `.tone/run/checkpoint.json` and an update to the same `src/tone.py`. The checkpoint is ignored by Git. Back it up before deleting `.tone` or moving machines.

Only one process may write a run directory. For a separate experiment, add `--run-dir .tone/another-run` consistently, including when checking status. If the data, seed, budget or model encoding changes incompatibly, use a new directory. For custom data use `--data DIR` with headerless UTF-8 `train.tsv`, `search.tsv` and `dev.tsv` files. Each row contains a lowercase label, a tab and a message. Each file must cover all three labels, without duplicate normalized text within or across files.

**Moving a run between computers.** Run `--setup` on the destination to create its own environment. Stop the original trainer and copy `.tone/run/checkpoint.json` to the same location in the new clone, taking care to preserve any existing run. Keep custom data and seed settings identical. The trainer checks data, budget and model reproducibility. Custom TSV files may use Windows CRLF endings and a UTF-8 BOM.

### What each round does

1. The [trainer](discovery/train.py) splits the original IAC training discussions into 4,837 fitting and 1,320 search replies. It holds the original 2,064 development replies for choosing the saved winner. No historical test replies or reader-study data enter training.
2. The [search engine](discovery/frontier/engine.py) varies character or word hashes, bucket counts, pooling and regression strength. It fits numerical weights, tries 2-, 4- and 8-bit quantization, and mutates integer expressions combining the learned score with text statistics. The search set chooses formulas, cuts and parents.
3. A complete program must fit in 1,024 bytes including its CLI. An isolated standard-library process verifies the search score before validation. The [research plan](research/FRONTIER-PLAN.md) distinguishes this ongoing search from a separate cross-validation study. Neither the trainer nor its best validation score proves discovery of a new algorithm.

After eight initial maps, each block of six rounds reserves one for sparse word IDs and one for a [combined score](research/FRONTIER.md#can-one-score-use-both-features). The latter fits word weights to the original labels or to the errors left by a byte-trigram fit. One in three combined rounds tries a [length adjustment](research/FRONTIER.md#short-replies-and-length-adjustment). If length adjustment exceeds the budget, the trainer tries smaller tables from the same round in descending search-score order. Only the first adjusted program that fits goes to validation. Other rounds can inherit a word map. The six highest-scoring parents keep their places. The remaining six places favor different feature families and pooling modes. Validation never chooses the parents.

**Resuming an earlier checkpoint.** The first completed round upgrades the checkpoint to version 2. It preserves the winner, counters and parents. Old per-budget search scores excluded 178 bytes of public interface code. They move to `legacy_kernel_frontier`. The new `frontier` counts complete files from `frontier_from_round` onward. The 1,024-byte winner limit already included the public interface. Use this version of the repository or newer on the receiving machine.

Batch scoring keeps each reply separate. Before saving a new best model, the trainer reruns the full validation split in an isolated Python process. A failed check stops training and preserves the last checkpoint.

Workers reuse text features and compute future rounds in parallel. If an earlier round changes the parent models, the trainer discards work based on the old parents and recalculates those rounds. This keeps the search order independent of worker speed. CPU usage can dip when parents change frequently, especially during the first rounds.

## How the classifier works

Two [ridge fits](discovery/frontier/linear.py) learn independently from the same training labels. Both tables and their decoders live in [tone.py](src/tone.py).

1. Strip the reply, lowercase it and encode as UTF-8. Each overlapping three-byte window `a, b, c` contributes the weight at `(961*a + 31*b + c) % 375`. Call the sum `B`. With α = 3579.93415, 216 of the 375 four-bit weights are nonzero.
2. Split the lowercase reply on whitespace and trim selected punctuation from each word. Look up the low 16 bits of CRC32 of its UTF-8 bytes. With α = 42.56561, keep the 24 IDs with the largest absolute coefficients and their signed eight-bit weights. Other IDs contribute zero. Call the sum `M`. Both tables count repeats and allow hash collisions.
3. For `L` words compute `16*(4*B+M)//(1+L)`, rounding down. Scores ≤ −69 give hostile, scores ≥ 23 give friendly and the rest give neutral. Blank input scores zero.

“I agree with you.” has `B = −11` and `M = 95`, scoring 163 for friendly. “Thank you!” scores −214 and is still mislabeled hostile.

## What changed in the local run

At round **374,307** (seed `20261230`), the saved winner came from round **345,618**. It scored 0.4896 macro-F1 on the search split. The table compares complete programs on the same 2,064 validation replies from 348 IAC discussions, using the [human rating thresholds](research/PROTOCOL.md).

| Program | Bytes | Macro-F1 | Accuracy | Hostile found / 276 | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier lexical rules | 1,024 | 0.2925 | 40.0% | 16 | 47 |
| Round 3,713 | 883 | 0.4633 | 51.3% | 88 | 179 |
| Round 25,789 | 977 | 0.4728 | 51.4% | 113 | 250 |
| Round 130,196 | 693 | 0.4736 | 51.6% | 100 | 209 |
| Round 345,618 (current) | 902 | 0.4861 | 52.4% | 105 | 184 |

Compared with round 130,196 the file grew by 209 bytes, correcting 345 errors and introducing 329. The macro-F1 difference was +0.0125. The 95% interval from [2,000 paired resamples](research/estimates.py) of whole discussions was [−0.0151, +0.0422]. It includes zero and excludes uncertainty from repeated model selection on validation data. Historical tests and reader data were left untouched.

- On 249 replies with at most ten words, macro-F1 rose from 0.3495 to 0.4540. The model found 18 of 35 hostile short replies, up from 4, but false alarms rose from 16 to 53. On the other 1,815 replies macro-F1 rose from 0.4822 to 0.4911. Exploratory paired 95% intervals for the differences were [+0.0291, +0.1894] across 131 discussions with short replies and [−0.0184, +0.0377] across 336 with longer replies.
- Holding weights fixed and retuning cuts on search only, validation macro-F1 was 0.4561 for trigrams alone and 0.3277 for words alone with length normalization. The combined score reached 0.4682 without normalization and 0.4861 with it.
- On 77 reused project examples macro-F1 rose from 0.2605 to 0.5307. Both answers were correct for 6 of 36 [contrast pairs](research/contrasts.tsv), up from 4. Only one of six sarcasm pairs passed.

After setup, run the [reproduction checks](tests/test_trainer.py) to refit the selected tables and verify predictions, scores and uncertainty without a private checkpoint or a full search.

**Windows (PowerShell)**

```powershell
.\.tone\env\Scripts\python.exe -m unittest discover -s tests -p test_trainer.py
```

**macOS / Linux**

```sh
.tone/env/bin/python -m unittest discover -s tests -p test_trainer.py
```

## Comparing search methods

In [five-fold cross-validation](research/FRONTIER.md) on 6,157 training replies from 1,127 discussions, sparse word weights scored **0.4360** macro-F1 under the complete 1,024-byte budget. Dense ridge scored 0.4130 and the archived 997-byte rules scored 0.3006. Sparse weights still missed 558 of 745 hostile replies. These scores measure selection procedures on different data from the checkpoint comparison above.

## Historical benchmarks

The following tables describe [archived controls](benchmarks/legacy). “Tone” refers to the previous 997-byte rules before adding the training entry point. The current 902-byte model has no score in these tables.

### Three-class evaluation on forum replies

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

### Three-class regression checks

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

### Secondary metrics · Binary attack and politeness proxies

Each cell is a binary F1 score. The [reference](EXPERIMENTS.md) specialist column uses the attack or politeness mode for its own task. The other columns treat hostile or friendly as the positive prediction.

| Prediction and target | Comments | Specialist | Reference default | 997 B | 364 B | 154 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hostile vs any attack · Wikimedia | 22,991 | 0.751 | 0.631 | 0.656 | 0.616 | 0.589 |
| Hostile vs recipient attack · Wikimedia | 22,991 | 0.682 | 0.631 | 0.615 | 0.593 | 0.558 |
| Friendly vs polite · Wikipedia | 874 | 0.576 | 0.583 | 0.563 | 0.535 | 0.461 |
| Friendly vs polite · Stack Exchange | 6,603 | 0.253 | 0.327 | 0.334 | 0.301 | 0.239 |

Of 2,721 comments labeled as attacks, the 997-byte predictor missed 1,236 (45.4%) and raised 322 false alarms. The dedicated attack mode missed 739 and raised 577 false alarms. These reused binary datasets cannot measure three-class accuracy. See [counts and metrics for all methods](research/results/proxies.json).

## Offline verification

**Windows (PowerShell)**

```powershell
py -3.13 -m unittest discover -s tests
py -3.13 -m benchmarks.threeway
```

**macOS / Linux**

```sh
python3 -m unittest discover -s tests
python3 -m benchmarks.threeway
```

## Data and license

The model stores numerical weights derived from IAC replies. The code uses [Apache 2.0](LICENSE). Keep documentation bilingual and use English for code, CLI and commits.

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Walker et al. (LREC 2012), [Internet Argument Corpus](https://aclanthology.org/L12-1643/) · [FourForums v1](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1)
