"""Training-only signals. A teacher never sees its target discussion or either evaluation split."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from benchmarks import iac
from discovery import train
from discovery.frontier.linear import targets


def crossfit(rows, order):
    groups = np.array([train.fold_id(r.discussion) for r in rows])
    y = targets(rows)
    target = np.empty(len(rows))
    for group in np.unique(groups):
        held = groups == group
        encoder = TfidfVectorizer(ngram_range=(1, order), min_df=3, max_features=50000, sublinear_tf=True)
        x = encoder.fit_transform(rows[i].text for i in np.flatnonzero(~held))
        teacher = LogisticRegression(alpha=.25, class_weight="balanced", max_iter=500).fit(x, y[~held])
        if teacher.classes_.tolist() != [0, 1, 2]:
            raise ValueError("A teacher needs all three classes in its fitting groups")
        probes = encoder.transform(rows[i].text for i in np.flatnonzero(held))
        prob = teacher.predict_proba(probes)
        target[held] = prob[:, 0] - prob[:, 2]
    return (1 - y + target) / 2


def uncertainty(rows, directory):
    data = iac.table(directory, "qr_averages.csv", "nicenasty_unsure")
    u = np.array([float(data[row.discussion, row.key]) for row in rows])
    if not np.all((0 <= u) & (u <= 1)):
        raise ValueError("Expected uncertainty in [0, 1]")
    return 1 / (1 + u)
