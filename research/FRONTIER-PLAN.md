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
