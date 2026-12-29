# Frozen transfer check · Hostility in news comments

English | [简体中文](TRANSFER-zh_CN.md)

This plan follows the IAC results. No changes to the models or thresholds in [the development freeze](results/development.json) at `39251c8`. No UCC model predictions or performance estimates have been inspected. The file header, size, row count and field encodings were checked. No UCC training or validation data will be used.

Use [Price et al. (2020)](https://aclanthology.org/2020.alw-1.15/), [Unhealthy Comments Corpus](https://github.com/conversationai/unhealthy-conversations/tree/55934d0079073095af8b69807d235e40c8aceff4), the official `corpus/test.csv` only. These are reader comments from The Globe and Mail. The binary `hostile` label refers to the comment. It need not target the interlocutor. A negative label cannot distinguish neutral from friendly. This is a secondary check of one decision across domains. Do not use the `healthy` label to infer friendliness or report three-class scores.

1. Reuse [IAC normalization](../benchmarks/iac.py). Exclude blank keys and matches with any earlier local, Wikimedia, Stanford or IAC response text, including unused splits. For duplicate UCC comments keep the first in file order. Do not use the labels to choose exclusions.
2. Test all fixed predictors, constants, six IAC ablations and seven compact or unrestricted models fit on IAC, plus both float controls. Verify their development freeze before scoring. Add always-hostile and the original dedicated attack mode as separate binary controls. Count only a hostile prediction as positive for each three-way classifier. No tuning, rebalancing or threshold selection.
3. Report positive-class precision, recall, F1 and the four confusion counts. Primary comparison within this check is Tone against the frozen word ridge model. Also provide descriptive counts on comments marked sarcastic or non-sarcastic and the subset with hostility-label confidence ≥ 0.8. Do not interpret this as sarcasm recognition. No thread identifier is provided here, so no independent-comment uncertainty claim.
4. Evaluate once with a locked program, publish aggregates only, and document overlaps and the [dataset license](https://creativecommons.org/licenses/by-nc-sa/4.0/). A change of domain and a change of labeling both affect this comparison.

The [WAC data analysis](https://aclanthology.org/2020.lrec-1.173.pdf#page=2) reports that the Wikimedia aggression and attack sets use the same comments. We therefore exclude the aggression set as a possible new test.
