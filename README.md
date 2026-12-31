# heuristic-tone-analysis

English | [简体中文](README-zh_CN.md) · [Training and migration](TRAINING.md) · [Research summary](research/HISTORY.md) · [Two-axis experiments](research/VECTORS.md)

Classify the tone of one English reply in **1,024 bytes** of Python. The single release [src/tone.py](src/tone.py) includes the learned numeric weights. It runs offline with the standard library and uses no neural network.

## Quick start

Run from the repository root. For prediction you can copy just `src/tone.py`. Training needs the full repository.

| Task | macOS / Linux | Windows PowerShell |
| --- | --- | --- |
| Predict | `python3 src/tone.py "Great job."` | `py -3 src\tone.py "Great job."` |
| First setup | `python3.13 src/tone.py --train --setup` | `py -3.13 src\tone.py --train --setup` |
| Start or resume | `python3 src/tone.py --train` | `.\.tone\env\Scripts\python.exe src\tone.py --train` |
| Inspect | `python3 src/tone.py --train --status` | `.\.tone\env\Scripts\python.exe src\tone.py --train --status` |
| Compare with the release | `python3 src/tone.py --train --review` | `.\.tone\env\Scripts\python.exe src\tone.py --train --review` |

Training uses all available CPUs by default and saves each round to `.tone/run/checkpoint.json`. Press **Ctrl+C** to stop. Repeat the start command to resume. Use `--review` to see how many predictions the winner fixes or loses. Both training and review leave the release untouched. To continue on another computer, [transfer the checkpoint separately](TRAINING.md).

### Python API

```python
from src.tone import predict

predict("Great job.")              # friendly
predict("Can we meet tomorrow?")  # neutral
predict("You are an idiot!")      # hostile

predict("sounds good.", scores=True)  # (88, 80)
predict("Sounds good.", scores=True)  # (88, 90)
```

## How two coordinates work together

`scores=True` returns `(direction, neutral_half_width)` as integers. These values are not probabilities. The default call returns just the label.

**Direction** combines overlapping byte trigrams, hashed words and a learned adjustment for exclamation marks and digits. **Neutral width** depends on whether the first character is uppercase. Inside the band the answer is `neutral`. Outside it the sign determines `friendly` or `hostile`. Training selects both adjustments. The second has a small effect.

For example, `sounds good.` and `Sounds good.` both score 88. The upper limits of their neutral bands are 80 and 90 respectively. This makes the first reply friendly and the second neutral, illustrating how sensitive the model is to writing style.

## Results and limits

The round 685,742 model scored **53.25% accuracy** and **0.4939 macro-F1** on 2,064 validation replies reused for selection. It got two more replies right than its predecessor. Hostile detections stayed at 108 of 276 and false alarms rose from 183 to 184. Short-reply predictions were unchanged.

Refitting on discussion groups gave macro-F1 of 0.4406 for the new procedure and 0.4412 for the previous one. The 95% interval for the difference includes zero. The classifier sees only one reply and still labels `Thank you!` hostile. Do not use it to moderate people automatically.

The [research summary](research/HISTORY.md) covers the byte limit, data, errors and historical results. The [reproducible comparison](research/VECTORS.md) tests one and two coordinates at different sizes.

## Data and license

The model stores numerical weights derived from IAC replies. The code uses [Apache 2.0](LICENSE). Keep documentation bilingual and use English for code, CLI and commits.

- Ellery Wulczyn, Nithum Thain & Lucas Dixon (2016), [Wikipedia Talk Labels · Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689.v6) · [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License)
- Danescu-Niculescu-Mizil et al. (ACL 2013), Stanford Politeness Corpus · [Wikipedia](https://convokit.cornell.edu/documentation/wiki_politeness.html) · [Stack Exchange](https://convokit.cornell.edu/documentation/stack_politeness.html) · © 2017–2020 The ConvoKit Developers · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Walker et al. (LREC 2012), [Internet Argument Corpus](https://aclanthology.org/L12-1643/) · [FourForums v1](https://github.com/sl-m-lab/Internet-Argument-Corpus/tree/95e3d0dc188220935016320ef3da5936a6508a2a/v1)
