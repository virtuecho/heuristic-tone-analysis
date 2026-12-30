"""Three-class comparisons with the same hashing and deployment byte accounting."""
from dataclasses import asdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from discovery.frontier.encoding import SLOT, tables
from discovery.frontier.features import Corpus, Map
from discovery.frontier.linear import BITS, CLIPPING, targets
from discovery.frontier.pareto import CAPS, EMPTY_GUARD, Frontier, Program
from research.estimates import macro_f1


def render(mapping, table, intercept):
    if not mapping.presence:
        raise ValueError("The two-margin compiler expects binary coordinates")
    prefix, index, loop = mapping.expression()
    imports = set(table.imports)
    if "zlib." in index:
        imports.add("zlib")
    start = ("import " + ",".join(sorted(imports)) + "\n" if imports else "") + table.declaration
    lookup = table.lookup.replace(SLOT, "(i+j)")
    first, second = map(int, intercept)
    guard = EMPTY_GUARD if max(first, second) > 0 else ""
    # The neutral logit is the origin. Ties go to neutral, then friendly.
    return (start + "def predict(t):" + guard + prefix + f"p={{{index} for {loop}}};"
            f"a,b=(v+sum({lookup} for i in p)for j,v in ((0,{first}),({mapping.width},{second})));"
            "return('neutral','friendly','hostile')[(a>0 and a>=b)-(b>0 and b>a)]\n")


def contrasts(x, y):
    """Relative class log scores suffice. All three labels enter both fits."""
    nb = MultinomialNB(alpha=1.0).fit(x, y)
    lr = LogisticRegression(alpha=4.0, class_weight="balanced", max_iter=500,
                            solver="lbfgs", tol=1e-5).fit(x, y)
    for method, w, bias in (("hashed-nb", nb.feature_log_prob_, nb.class_log_prior_),
                            ("hashed-logistic", lr.coef_, lr.intercept_)):
        yield method, w[[0, 2]] - w[1], bias[[0, 2]] - bias[1]


def classify(margins):
    a, b = margins.T
    return np.where((a > 0) & (a >= b), 0, np.where((b > 0) & (b > a), 2, 1))


def metric(actual, predicted):
    return float(macro_f1(np.bincount(3 * actual + predicted, minlength=9).reshape(3, 3)))


def options(mapping, w, bias, valid, truth):
    for bits in BITS:
        peak = 2 ** (bits - 1) - 1
        for clip in CLIPPING:
            scale = peak / max(float(abs(w).max()) * clip, 1e-12)
            q = np.rint(w * scale).clip(-peak, peak).astype(np.int8)
            intercept = np.rint(bias * scale).astype(np.int64)
            variants = [(render(mapping, table, intercept), table.codec) for table in tables(q.ravel(), bits)]
            source, codec = min(variants, key=lambda pair: len(pair[0].encode()))
            if len(source.encode()) > max(CAPS):
                continue
            score = metric(truth, classify(valid @ q.T + intercept))
            yield Program(source, score, dict(**asdict(mapping), bits=bits, clip=clip, codec=codec))


def search(train, dev, kinds=("letter", "bigram", "trigram", "char3", "word"),
           widths=(7, 19, 53, 97, 251, 509, 1021, 1531)):
    train_y, dev_y = targets(train), targets(dev)
    texts = [row.text for row in (*train, *dev)]
    results = {key: Frontier() for key in ("hashed-nb", "hashed-logistic")}
    for kind in kinds:
        corpus = Corpus(texts, kind)
        for width in widths:
            x = corpus.counts(width)
            x.data[:] = 1
            for name, w, bias in contrasts(x[:len(train)], train_y):
                results[name].extend(options(Map(kind, width, True), w, bias, x[len(train):], dev_y))
    return results
