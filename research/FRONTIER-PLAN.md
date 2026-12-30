# Byte-constrained search plan

English | [简体中文](FRONTIER-PLAN-zh_CN.md) · [Earlier study](README.md)

This is an exploratory follow-up to `3bd1e31`. The earlier studies have already inspected this domain. They also motivated the new methods. No new external test or independent human annotation is claimed. Fix the comparison procedure before searching.

## Question and data

Can a single, numeric Python function learned from English replies beat the frozen lexical predictors within the same source budget? Measure three-class macro-F1 on the [IAC labels](PROTOCOL.md). All three classes count, including an absent class with F1 zero. Report accuracy, confusion counts and per-class scores too.

Use only the original 6,157 **training** replies for grouped cross-validation. Map each discussion to the first eight hexadecimal digits of SHA-256 of `frontier-v1:` plus the discussion ID, modulo five. For each outer fold `i`, fit on three groups, select on group `(i+1) % 5` and score only on group `i`. One prediction per reply per method and ceiling. No model fit, threshold, vocabulary or candidate selection may access its scoring fold. Commit the search space and code before inspecting outer performance. Pool confusion counts across folds. Estimate uncertainty with the earlier paired 2,000-draw discussion bootstrap. This conditioning on fitted models excludes training variability.

Develop the implementation and produce distributable examples on the previous train/development split. Select those files only by development results. Their development scores and the cross-validation performance of the search procedure answer different questions. Leave the original IAC test, UCC test and Civil Comments reader study out. The published diagnostic pairs and new user-supplied counterexamples are diagnostic only. No label inferred from politeness or personal attacks enters the three-way score.

## Budget and comparisons

- Compare 128, 154, 256, 364, 512, 997 and 1,024 bytes. Include the complete standalone UTF-8 source, imports, unpacking, parameters and final newline. Exclude the interpreter and standard library. No neural networks or runtime dependencies outside Python's standard library. No regular expressions or specified sentiment vocabulary in the new numeric predictors.
- Start with character n-grams, deterministic hashing and fitted linear weights. Include quantization and real encoded byte cost. Compare frozen rules, fixed lexicons, constants, Naive Bayes and hashed logistic regression. Label unbounded controls. Compare automatic formula search with random search under matched evaluation counts where feasible. Treat the language model as a programming aid. This study has no independent treatment arm to measure its effect.
- A smaller feasible candidate may win any larger budget. Use development macro-F1 first, then fewer bytes, then a deterministic tie break. A candidate is dominated when another has no more bytes and no lower score with at least one strict improvement. Publish the observed development frontier, separately from the out-of-fold scores at fixed ceilings. Never declare a global optimum or discard declines from the test report.
- Generated code must match the training implementation, run in isolated standard-library Python and expose exactly one `predict(text)` function. Report infeasible methods rather than excluding bytes. Preserve the original three files and earlier frozen results.

## Fixed comparison for the first run

The [runner](frontier.py) uses seed `20261230` in every fold. A pilot inspected the existing fit/search split of the training partition to choose the sparse representation. This makes the comparison exploratory even with grouped scoring. Freeze the following settings before collecting outer scores.

- Score complete CLI releases first. Also measure the importable function with the same `predict(text)` interface and no CLI (165 bytes less). An entry requires all five folds to fit the ceiling. The archived controls retain their original file sizes and interfaces. The two constant decisions have no source budget assigned.
- Run the full [ridge](../discovery/frontier/linear.py) and [multiclass](../discovery/frontier/multiclass.py) grids with their pinned defaults. For sparse ridge, take raw or punctuation-trimmed words, count or presence pooling, α of 16 or 256 and 16 to 152 ranked entries. Keep 16-bit CRC32 residues observed in at least one in a thousand fitting replies and fewer than all. Rank by absolute fitted coefficient. Store signed 8-bit values beside the IDs. Omitted IDs score zero.
- Pair random and evolutionary expression proposals on the initial eight maps at α = 32. Only include maps where both complete 96 distinct eligible formula evaluations. Record that count per fold. Use all available initial maps for the population searches.
- Compare 96 rounds of the original search, a population protecting the top six with remaining places prioritized by feature family and pooling mode, and the latter with an indexed word proposal every sixth round after initialization. These arms match round counts, not computing time or numbers of legal formulas. No adaptive stopping. The search split alone chooses the round in each fold. This differs from choosing a live checkpoint on repeated validation scores.
- The primary contrasts use the 1,024-byte CLI. Report paired discussion intervals for the differences specified in the runner. They are descriptive and unadjusted for multiple comparisons. Preserve every fold's non-dominated selection curve, including configurations that lose on the scoring fold.

## Follow-up after the first comparison

The [combined study](combined.py) reuses these five folds after seeing the first comparison and the checkpoint's short-reply weakness. Its choices also reflect fit/search pilots. Compare four fixed procedures at 1,024 CLI bytes. Report the pooled score first, then exploratory slices of at most ten whitespace-separated words and longer replies. Use paired discussion intervals against the byte-only arm.

1. Use 4-bit trigram counts with α = 2048 and 157, 251, 321, 367 or 509 buckets.
2. Use trimmed word counts with α of 64, 256 or 1024 and 12, 24, 48, 64, 96 or 128 signed weights.
3. Add the two integer scores with a multiplier of 1, 2, 4 or 8 on the byte score and at most 64 ranked word weights. Fit both sets of coefficients to the same targets.
4. Repeat with word weights fitted to the remaining error after subtracting the unquantized trigram contribution from each fitting target.

In each arm compare the raw sum with 16 times the sum divided by one plus the word count, rounded down. Use inner macro-F1, then actual size and source order. Verify every selected program in isolated Python. No subgroup influences selection.
