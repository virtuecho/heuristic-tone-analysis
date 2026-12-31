# Can a second score improve a 1 KB classifier?

English | [简体中文](VECTORS-zh_CN.md) · [Project home](../README.md)

## Comparison fixed before scoring

The [runner](vectors.py) uses only the original 6,157 IAC training replies and the [five discussion folds](FRONTIER-PLAN.md). For fold i, score group i, select on (i+1) mod 5 and fit on the other three. A preliminary fit/search pilot and the previous studies used this domain, so the comparison is exploratory. The original development, historical test and reader-study sets are outside this comparison.

The primary comparison is joint two-axis versus scalar quantization at 1,024 bytes. Also report 4,096 bytes and unbounded float controls. Both caps count the complete UTF-8 program including the public interface. Inner macro-F1 selects the program, then fewer bytes and lexical source order break ties. Rebuild each selected recipe and compare every emitted prediction with integer batch inference in isolated Python. Pool outer predictions before computing macro-F1 and accuracy. Report 2,000 paired discussion resamples for preselected differences, also on replies with at most ten whitespace-separated words. These descriptive intervals exclude refitting and multiple-comparison adjustments.

- Refit the settings from round 345,618, including both tables, and recalibrate its cuts on each inner split. This is a control for the earlier recipe, not a new test of the published file.
- Fit ridge on overlapping byte trigrams (375, 509, 1,021 or 2,039 buckets, α 2048) or on trimmed words, three- or four-character prefixes, or words plus adjacent pairs (4,096 or 65,536 buckets, α 256). Use inverse class frequency and downweight counts beyond 100 per reply. For word maps require fitting support of at least 0.1% and less than 100%. Rank by absolute direction coefficient times document frequency to the power 0.35. Keep 48, 80, 112, 144, 256 or 768 IDs.
- Compare a scalar code, separate four-level axes, a joint 16-entry table and a joint table using two extra fitting targets. Every index costs four bits. Direction is F−H and evidence is F+H−2N for one-hot labels F, N, H. Multiply evidence by 0.5. For the last variant, add the standardized IAC agreement and attack ratings multiplied by 0.5 during clustering only. The exported table retains direction and evidence.
- Compare raw sums and 16 times each sum divided by word count plus 1 or 24, rounding down for integers. Search 21 empirical direction quantiles plus zero. For each shift, try every distinct observed value of the absolute shifted direction plus evidence as the neutral boundary. Keep ties together.
- Float controls use every eligible coordinate without quantization, with the same maps and length settings. They are analytic references without a source-size claim.
