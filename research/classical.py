"""Unrestricted, supervised bag-of-words and character baselines."""
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def fit(train):
    text = [r.text for r in train]
    labels = [r.label() for r in train]
    models = {
        "word-nb": make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0)),
        "char-svm": make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                            min_df=3, max_features=50000),
            LinearSVC(C=1.0, class_weight="balanced", dual=True, random_state=20261229,
                      max_iter=3000),
        ),
    }
    return {name: model.fit(text, labels) for name, model in models.items()}
