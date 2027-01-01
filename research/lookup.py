"""Reproduce the direct-table release, check both scores and time warm prediction."""
from hashlib import sha256
import json
import platform
from statistics import median
import subprocess
import sys

from benchmarks.evaluate import read_data
from benchmarks.iac import LOCAL
from discovery import train
from discovery.frontier import engine
from research.vectors import strict_refit

# Run only the two trusted numeric exports produced below, never input text as code.
RUNNER = """
import json, sys, time
a, b, texts = json.load(sys.stdin)
models = []
for source in (a, b):
    namespace = {'__name__':'timed'}
    exec(compile(source, '<predictor>', 'exec'), namespace)
    models.append(namespace['predict'])

def measure(model):
    start = time.perf_counter_ns()
    for text in texts:
        model(text)
    return time.perf_counter_ns() - start

for model in models:
    measure(model)
times = [[], []]
for i in range(10):
    for j in (i%2, 1-i%2):
        times[j].append(measure(models[j]))
print(json.dumps(times))
"""


def compare():
    if (train.HOME / "data" / "train.tsv").exists():
        raise ValueError("This comparison uses the public IAC data only")
    fit, search, dev = train.inputs(train.HOME / "data")
    original = strict_refit(fit, search, engine.refit_tables(fit, search))
    direct = engine.direct_lookup(original)
    if [p.params["codec"] for p in (original, direct)] != ["deflate", "huffman"]:
        raise ValueError("Expected the two release layouts")
    sources = [engine.rebuild(p.params) for p in (original, direct)]
    result = dict(python=platform.python_version(), machine=platform.machine(), system=platform.system(),
                  layouts=[dict(bytes=len(s.encode()), sha256=sha256(s.encode()).hexdigest()) for s in sources])
    texts = [r.text for r in fit + search]
    groups = dict(training=texts, validation=[r.text for r in dev],
                  regression=[t for split in LOCAL for _, t in read_data(split)])
    for rows in groups.values():
        a, b = (engine.predict_source(s, rows, with_scores=True) for s in sources)
        if a != b or a[1] is None:
            raise ValueError("Layout changed predictions or scores")
    result["verified_rows"] = {k: len(v) for k, v in groups.items()}
    samples = json.loads(subprocess.check_output([sys.executable, "-I", "-S", "-c", RUNNER],
                                                input=json.dumps([*sources, texts]), text=True))
    for layout, times in zip(result["layouts"], samples, strict=True):
        layout.update(batch_ns=times, median_us_per_reply=median(times) / (1000 * len(texts)))
    result["median_time_ratio"] = median(samples[1]) / median(samples[0])
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, sort_keys=True))
