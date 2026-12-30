# heuristic-tone-analysis

English | [简体中文](./README-zh_CN.md)

## About the project

heuristic-tone-analysis is an offline tone classifier for English replies. Given a single reply, it predicts `friendly`, `neutral`, or `hostile` using only the text of that reply.

The project explores how well a classifier can recognize tone when the entire program must fit in **1,024 bytes**. The current [`src/tone.py`](src/tone.py) fits 424 learned weights, their decoder, the scoring formula and the command-line interface into **977 UTF-8 bytes**. This count excludes the Python interpreter, training tools, data and checkpoints.

The repository includes a trained model, so you can make predictions immediately. You can also run a local search for better weights and scoring formulas. Training saves results to a checkpoint and leaves `src/tone.py` unchanged.

**Limitations** The model labels “Thanks!” friendly but “Thank you!” hostile. Use it to experiment with small classifiers. Do not use it to moderate people.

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
& "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" src\tone.py "Thanks!"
```

**Use the Windows Python launcher (`py`)**

```powershell
py -3 src\tone.py "Thanks!"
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
python3 src/tone.py "Thanks!"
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

predict("Thanks!")                # friendly
predict("Can we meet tomorrow?")  # neutral
predict("I hope you fail.")       # hostile
```

## Training options (all platforms)

Training runs until you press Ctrl+C. Keep the terminal open and the machine awake. If you see `Setup required`, rerun the setup command for your platform. Training requires no API key or AI agent.

**CPU use.** The trainer automatically uses one search process per logical CPU available to Python on this machine. A run with fewer rounds uses at most one worker per requested round. Only the coordinator writes the checkpoint. No GPU is required or used.

For a quieter run or lower memory use, set a limit. Use `--workers 1` for serial training. You can stop with Ctrl+C and change the worker count on resume without resetting progress. Omit the option to use all available CPUs again.

Append options to your platform’s training command. Use `--workers 4` to limit training to four processes. Use `--rounds 50` for 50 additional rounds or `--minutes 60` for about an hour. Training stops at a round boundary.

- **Save and stop.** The coordinator saves rounds in order by atomically replacing `.tone/run/checkpoint.json`. Press Ctrl+C to stop. Workers may take a moment to exit. Resume starts after the last saved round and repeats any unsaved work.
- **Keep the best.** The checkpoint stores the best numeric weights, expression, thresholds, validation metrics and recent search state. A higher validation macro-F1 wins. Equal scores favor fewer bytes. The score can plateau. The progress field `rounds_since_best` counts completed rounds since the last improvement. Repeated selection on validation data can overfit.
- **Review later.** Training never overwrites `tone.py`, writes another predictor file, commits changes or contacts an agent. When ready, ask for a review of `.tone/run/checkpoint.json` and an update to the same `src/tone.py`. The checkpoint is ignored by Git. Back it up before deleting `.tone` or moving machines.

Only one process may write a run directory. For a separate experiment, add `--run-dir .tone/another-run` consistently, including when checking status. If the data, seed, budget or model encoding changes incompatibly, use a new directory. For custom data use `--data DIR` with headerless UTF-8 `train.tsv`, `search.tsv` and `dev.tsv` files. Each row contains a lowercase label, a tab and a message. Each file must cover all three labels, without duplicate normalized text within or across files.

**Moving a run between computers.** Run `--setup` on the destination to create its own environment. Stop the original trainer and copy `.tone/run/checkpoint.json` to the same location in the new clone, taking care to preserve any existing run. Keep custom data and seed settings identical. The trainer checks data, budget and model reproducibility. Custom TSV files may use Windows CRLF endings and a UTF-8 BOM.

### What each round does

1. The [trainer](discovery/train.py) splits the original IAC training discussions into 4,837 fitting and 1,320 search replies. It holds the original 2,064 development replies for choosing the saved winner. No historical test replies or reader-study data enter training.
2. The [search engine](discovery/frontier/engine.py) varies character or word hashes, bucket counts, pooling and regression strength. It fits numerical weights, tries 2-, 4- and 8-bit quantization, and mutates integer expressions combining the learned score with text statistics. The search set chooses formulas, cuts and parents.
3. A complete program must fit in 1,024 bytes including its CLI. An isolated standard-library process verifies the search score before validation. The [research plan](research/FRONTIER-PLAN.md) distinguishes this ongoing search from a separate cross-validation study. Neither the trainer nor its best validation score proves discovery of a new algorithm.

The trainer computes byte and character features in batches while keeping replies separate. It can also score some models in batches on validation data. Before saving any new best model, it reruns the whole validation split in an isolated Python process. A failed check stops training and preserves the previous checkpoint.

Workers reuse text features and compute future rounds in parallel. If an earlier round changes the parent models, the trainer discards work based on the old parents and recalculates those rounds. This keeps the search order independent of worker speed. CPU usage can dip when parents change frequently, especially during the first rounds.

## How the classifier works

The Base85 string stores a zlib-compressed table of 424 weights learned by [ridge regression](discovery/frontier/linear.py) with α = 2048. [Quantization](discovery/frontier/encoding.py) clips the coefficients at 0.8739310134954583 times the largest absolute coefficient, maps them to integers from −127 to 127 and adds 127 for storage. Prediction uses no regular expressions or preset sentiment vocabulary.

1. Strip outer whitespace. Lowercase the result and encode it as UTF-8. For every overlapping byte pair `a, b`, add `W[(31*a+b) % 424] - 127` to a sum `S`. Repeats count. Unrelated pairs can share a bucket.
2. On the stripped text **before lowercasing**, count words split on whitespace `w`, question marks (`?`) `q`, distinct characters `d` and uppercase characters `u`. Distinct characters include internal spaces and punctuation. The [selected formula](discovery/frontier/formulas.py) is `(16*S // (1+w+q)) * (d+u)`. The division rounds down before multiplication.
3. Scores ≤ −10,374 give `hostile`, scores ≥ 2,848 give `friendly` and all others give `neutral`. Empty and whitespace-only inputs score zero.

“Thanks!” scores `(16*64 // 2) * 8 = 4096`. “Thank you!” scores `(16*(-251) // 3) * 11 = -14729`. The model assigns opposite labels to two ways of expressing gratitude.

## What changed in the local run

On the 2,064 English forum replies used for model selection, macro-F1 rose from **0.4633 to 0.4728** and hostility false alarms rose from **179 to 250**. The model still labels “I hate you.” neutral.

The checkpoint contained **41,214 completed rounds** with seed `20261230`. Round **25,789** won with search macro-F1 of 0.4789 and validation macro-F1 of 0.4728. All rows below use the same 2,064 validation replies from 348 discussions and the same [IAC rating thresholds](research/PROTOCOL.md). Byte counts include the CLI and training entry point.

| Program | Bytes | Macro-F1 | Accuracy | Hostile found / 276 | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier lexical rules | 1,024 | 0.2925 | 40.0% | 16 | 47 |
| Round 3,713 | 883 | 0.4633 | 51.3% | 88 | 179 |
| Round 25,789 (current) | 977 | 0.4728 | 51.4% | 113 | 250 |

Compared with round 3,713, the new model corrected 215 predictions and introduced 213 errors. Hostile recall rose from 31.9% to 40.9% while precision fell from 33.0% to 31.1%. Friendly, neutral and hostile F1 now measure 0.6189, 0.4458 and 0.3537.

**How much confidence to place in the gain.** The macro-F1 difference was +0.0095. A [paired bootstrap](research/estimates.py) with 2,000 draws of whole discussions gave a 95% interval of [−0.0129, +0.0321]. It includes zero and holds both selected models fixed. Repeated selection on these replies can overfit. The IAC and UCC test splits and the pending reader study stayed outside this review.

- **Formula comparison.** With the same 424 weights, recalibrating both cuts on the search split gave validation macro-F1 of 0.4510 for `S`, 0.4695 for `16*S // (1+w)` and 0.4702 after multiplying by `d+u`. Including question marks in the denominator gave 0.4728.
- **Diagnostics.** On 77 reused project examples, macro-F1 fell from 0.3951 to 0.3813. On 36 [contrast pairs](research/contrasts.tsv), the number with both answers correct fell from 3 to 2. None of the six sarcasm pairs passed.

After setup on macOS or Linux, run this [check](tests/test_trainer.py) to refit both tables in memory and verify the current predictions, scores and interval. It requires neither a saved checkpoint nor a repeat of the full search.

```sh
.tone/env/bin/python -m unittest discover -s tests -p test_trainer.py
```

## Historical benchmarks

The following tables describe [archived controls](benchmarks/legacy). “Tone” refers to the previous 997-byte rules before adding the training entry point. The current 977-byte model has no score in these tables.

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
