# Training and moving a run

English | [简体中文](TRAINING-zh_CN.md) · [Home](README.md) · [Research summary](research/HISTORY.md)

Use the repository root as your working directory. The only entry point is [src/tone.py](src/tone.py). Training needs the full checkout. Prediction needs only that file and Python's standard library.

## First run

Install 64-bit Python 3.13 with venv and make sure curl is available. Setup accepts Python 3.12 or newer with compatible [training packages](research/requirements.txt). Run setup once on each computer. It creates `.tone/env`, installs the packages and verifies three public IAC files in `.tone/data` against the [pinned hashes](benchmarks/iac.py). Setup needs internet access. Training runs offline without an API key or agent.

| Task | macOS / Linux | Windows PowerShell |
| --- | --- | --- |
| Set up | `python3.13 src/tone.py --train --setup` | `py -3.13 src\tone.py --train --setup` |
| Start or resume | `python3 src/tone.py --train` | `.\.tone\env\Scripts\python.exe src\tone.py --train` |
| Inspect | `python3 src/tone.py --train --status` | `.\.tone\env\Scripts\python.exe src\tone.py --train --status` |
| Compare with the release | `python3 src/tone.py --train --review` | `.\.tone\env\Scripts\python.exe src\tone.py --train --review` |

Once set up, `py -3.13 src\tone.py --train` also locates the project environment on Windows. You can substitute the path to a suitable Python executable for the launcher. Keep the training terminal open and the machine awake. Use a second terminal for status. Press **Ctrl+C once** in the first and let workers exit. Restart with the same command to continue after the last completed round.

## Saved progress

The coordinator commits each completed round in order by atomically replacing **`.tone/run/checkpoint.json`**. It contains the winning numeric recipe, scores, counters and enough search state to continue. Unsaved work may repeat. Only one trainer can write a run. Training never changes source files, creates another public classifier or commits to Git.

- `best_round`, `validation_macro_f1` and `bytes` describe the saved winner. Higher validation macro-F1 wins. Ties favor smaller files. `rounds_since_best` can grow indefinitely.
- `validation_accuracy` and `validation_correct` show the share and count of correct replies. Read them alongside `validation_hostile_found` and `false_alarms`. A change can improve overall accuracy while flagging more non-hostile replies.
- `matches_src_tone_py` compares the winner's complete source digest with the checked-out file. A difference can mean either the local run or the release has advanced. Review before replacing the release. Check hostile hits, false alarms and performance on short replies as well as the overall score.
- When an upgrade refit is pending, `floor_refit_round` gives its round number and `rounds_until_refit` counts how many more rounds to run, including that round. Resume with the usual command. Both fields disappear after the attempt, even if the previous winner stays ahead.
- The method table describes feasible proposals and scores since the printed starting round. A method first appears after a round of that kind. Some proposals fall back to an earlier stage. For a winning model, inspect the reported inputs, direction levels and evidence levels. One level means that coordinate stays fixed across states.
- Older compatible checkpoints keep their winner and counts. On the first completed round, format 1 moves old size records to `legacy_kernel_frontier`. Format 2 counts the complete public interface, including its 178 bytes of wrapper code. Use a checkout that understands the new recipes when resuming.

## Compare the winner with the release

Run `--review` in a second terminal after setup. Use the same `--run-dir`, `--data` and `--seed` as training. It reads one completed save without pausing training. It checks the input signature, reconstructs the winner, verifies its bytes and repeats the validation predictions in isolated Python. It prints aggregate counts only and never writes the checkpoint or the release.

For all replies and separately for replies up to ten words and longer ones, `fixed` counts corrections, `lost` counts newly wrong predictions and `changed_but_wrong` counts switches between two wrong answers. Identical predictions share one line marked `both`. For changed predictions across multiple discussions, `paired_ci95` estimates uncertainty in the macro-F1 difference (checkpoint minus release) from 2,000 paired discussion resamples. Private TSVs have no group IDs, so the interval is omitted. These validation data have already influenced selection.

When both programs expose `scores=True`, `direction_changed` and `half_width_changed` count replies where each integer changed. `both_changed` is their overlap. A score can move without crossing a decision boundary. If either program lacks this interface, review reports which one supports it and still compares labels.

For a winner with scores, `checkpoint_errors` separates wrong directions, non-neutral replies inside the band and neutral replies outside it. `min_errors_from_pairs_alone` gives the fewest errors possible on these rows using only the two integers. It overlaps the three error categories. See [error analysis](research/HISTORY.md).

The `width_ablation` comparison holds the checkpoint’s directions fixed. The trainer finds the constant nonnegative half-width with the best macro F1 on **search** replies, choosing the smallest on ties. It then compares that fixed width with the saved widths on validation. Here `fixed`, `lost` and the F1 difference describe the checkpoint relative to `fixed_width`. This diagnostic neither changes the model nor adds training rounds.

## Another computer

1. Stop the source run. Back up the JSON file. Git ignores `.tone/`, so a clone alone starts fresh. For an older checkpoint, first finish one round with this version on the source computer. The save includes the original compressed bytes for zlib-based winners. The destination verifies them against the numeric weights before rebuilding.
2. Check out the same code on the destination. Run setup there to build a native environment. Leave the original virtual environment on the source computer.
3. Create `.tone/run` if needed and copy just `checkpoint.json` into it. Preserve any existing run separately. Copy any custom TSV files and keep the same seed.
4. Check status, then resume. A changed data signature, seed, byte budget or irreproducible winner stops the run before saving. Use a separate directory for incompatible experiments. Machine-dependent numerical libraries can affect later proposals.

## Options

Append these to the training command. The defaults use all logical CPUs available to Python and no GPU. Each worker has a memory cost. Parallel lookahead is discarded when an earlier round changes the parent pool.

| Option | Effect |
| --- | --- |
| `--workers 4` | Limit to four processes. Use 1 for serial execution. Changing this on resume is safe. |
| `--rounds 50` | Add 50 rounds. A short run uses at most one worker per requested round. |
| `--minutes 60` | Finish near one hour at a round boundary. Without a time or round limit, run continuously. |
| `--run-dir .tone/other` | Use a separate run. Include the same option for status and resume. |
| `--seed 20261230` | Default seed. Changing it requires a new run. |
| `--data DIR` | Use pinned IAC files or a private three-way split. |

For private data, supply headerless UTF-8 files `train.tsv`, `search.tsv` and `dev.tsv`. Each row needs one of `friendly`, `neutral`, `hostile`, a tab, then the message. Include all three labels in every split. Keep related messages in one split and avoid duplicate normalized text anywhere. CRLF and a UTF-8 BOM are accepted. Private data needs no extra survey columns. The trainer can still learn both coordinates.

## How a round earns a checkpoint

The [trainer](discovery/train.py) fits weights on 4,837 replies, selects formulas, thresholds and parents on 1,320 separate replies, and compares one selected candidate per feasible round on 2,064 validation replies. The historical test and independent reader study stay out. Reusing validation for many rounds can overfit it.

After eight initial maps each six-round cycle reserves two rounds for [vector tables](research/VECTORS.md), one for conditional decisions, one for sparse words and one for combined byte and word scores. The remaining round can evolve expressions. Custom data follows the same schedule. Parallel workers send results in round order.

Each feasible round scores every search and validation reply in a batch. An isolated Python process checks up to 32 evenly spaced replies and two blank inputs against the exported program. An error outside that sample can escape the spot check on a nonwinning proposal. If batch arithmetic could overflow, Python handles every reply instead. **Before saving a new winner**, the coordinator runs the complete exported program on both splits and the two blank inputs. It checks the labels against the batch where available, plus the search macro F1 and validation confusion matrix. A mismatch preserves the last checkpoint.

When the parent list changes, workers can keep a pending result if its round would receive exactly the same ordered inputs in serial training. The coordinator resubmits affected rounds and still saves results in order. Changing the number of workers on resume uses the same checkpoint.

Starting at round 22, one in eight vector rounds reserves a bit to distinguish words from adjacent pairs. It alternates ordered and sorted pairs, with IDs ranked by direction alone or by both axes. New vector candidates include the public scores interface in their byte cost. Earlier recipes still rebuild with their original interface.

Round 28 and every eighth vector round after it give each message one more lookup in the shared table of 16 vectors. The trainer rotates through `marks` (question and exclamation marks), `surface` (exclamation mark, digits, initial uppercase) and `brief` (question mark and length up to ten words). You can see these families in `--status`. Their short-reply recall can be poor, so check both length groups with `--review`.

Starting at round 31, one in eight vector rounds tries [separate punctuation tokens](research/OBSERVATIONS.md). Round 31 counts every token, 55 adds a shared weight for the two ends and 79 counts each distinct token or adjacent pair ID once. The cycle then repeats with varying regularization. The length denominator still counts whitespace-separated words. The trainer learns both scores for each retained ID. The same schedule applies on resume, without replaying earlier rounds.

Each worker can reuse one fixed pair of weight tables when the full fitting and search rows, including their labels, are unchanged. The cache lives only in memory. It contains no validation results and adds nothing to the file you move between computers.

A fresh run tries the [denominator floor](research/VECTORS.md) at round 14. A pre-upgrade checkpoint tries the same refit once in the next conditional round, then resumes the normal schedule. The search data select among minimum denominators from 2 to 11. Status shows `minimum_denominator` when an extra floor is active. Keep a pre-upgrade backup if you may need an older trainer, which cannot reconstruct models with new parameters.

For conditional rounds the trainer now counts the score interface during both the direction and the neutral-width search. A smaller first stage can win only if it also returns both scores. The trainer still rebuilds older label-only checkpoints.

A checkpoint that already ran the original floor refit also gets one chance to try the direct table layout. The trainer keeps the original layout if it is smaller. It stores the verified compressed bytes in the checkpoint so another machine can rebuild the winner without recompressing. The training command and checkpoint path are unchanged.
