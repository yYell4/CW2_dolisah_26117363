"""
Shared code for the sentiment app: data loading, the lexicon classifier, the feature views
and the models. The settings match the final choices made in the notebook.
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Binarizer, StandardScaler
from sklearn.svm import LinearSVC

SEED = 42
LABEL = "review_score"
DATA_DIR = Path(__file__).parent


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
def load_data():
    # Loads the training set, the test set and the lexicon from the app's folder.
    train = pd.read_csv(DATA_DIR / "reviews_Video_Games_training.csv")
    test = pd.read_csv(DATA_DIR / "reviews_Video_Games_test.csv")
    vocabulary = [c for c in train.columns if c != LABEL]
    lex = pd.read_csv(DATA_DIR / "Games_senti_lexicon.tsv", sep="\t", header=None,
                      names=["word", "score"], keep_default_na=False)
    lexicon = dict(zip(lex.word.astype(str), lex.score.astype(float)))
    return {
        "X_train": train[vocabulary].to_numpy(dtype=float), "y_train": train[LABEL].to_numpy(),
        "X_test": test[vocabulary].to_numpy(dtype=float), "y_test": test[LABEL].to_numpy(),
        "vocabulary": vocabulary, "lexicon": lexicon,
    }


def text_to_counts(text, vocabulary):
    # Turns a typed review into the same format as the dataset: a count for each of the
    # 2,000 words. Words of two or more letters or digits are kept, as in the dataset
    # (for example, "don't" becomes "don").
    index = {w: i for i, w in enumerate(vocabulary)}
    x = np.zeros(len(vocabulary))
    for token in re.findall(r"\b\w\w+\b", text.lower()):
        if token in index:
            x[index[token]] += 1
    return x


# ----------------------------------------------------------------------------------------
# Lexicon classifier (the same method as in the notebook)
# ----------------------------------------------------------------------------------------
def log_ratio(X, y):
    # Smoothed log-ratio: above 0 means the word is more typical of positive reviews.
    pos = X[y == 1].sum(axis=0) + 1
    neg = X[y == 0].sum(axis=0) + 1
    return np.log(pos / pos.sum()) - np.log(neg / neg.sum())


class LexiconClassifier(BaseEstimator, ClassifierMixin):
    # A review's score is the sum of its word scores; above the threshold means positive.
    # The options switch on the improvements described in the notebook.

    def __init__(self, lexicon=None, vocabulary=None, tune_threshold=True, normalise=False,
                 correct="none", add_missing=False, min_reviews=20, min_strength=0.3):
        self.lexicon = lexicon
        self.vocabulary = vocabulary
        self.tune_threshold = tune_threshold
        self.normalise = normalise
        self.correct = correct
        self.add_missing = add_missing
        self.min_reviews = min_reviews
        self.min_strength = min_strength

    def _score(self, X):
        s = X @ self.weights_
        return s / np.maximum(X.sum(axis=1), 1.0) if self.normalise else s

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.array([0, 1])
        base = np.array([self.lexicon.get(w, 0.0) for w in self.vocabulary])
        in_lex = np.array([w in self.lexicon for w in self.vocabulary])
        w = base.copy()
        lr = log_ratio(X, y)
        lr_scaled = lr * base[in_lex].std() / lr[in_lex].std()
        enough = ((X > 0).sum(axis=0) >= self.min_reviews) & (np.abs(lr) >= self.min_strength)
        disagree = in_lex & enough & (np.abs(base) >= 0.5) & (np.sign(base) != np.sign(lr))
        if self.correct == "replace":
            w[disagree] = lr_scaled[disagree]
        if self.add_missing:
            added = (~in_lex) & enough
            w[added] = lr_scaled[added]
        self.weights_ = w
        if self.tune_threshold:
            s = self._score(X)
            cands = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
            f1s = [f1_score(y, (s > t).astype(int), average="weighted") for t in cands]
            self.threshold_ = float(cands[int(np.argmax(f1s))])
        else:
            self.threshold_ = 0.0
        return self

    def decision_function(self, X):
        return self._score(np.asarray(X, dtype=float)) - self.threshold_

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


LEX_ORIGINAL = dict(tune_threshold=False)
LEX_IMPROVED = dict(tune_threshold=True, normalise=True, correct="replace", add_missing=True)


class LexiconFeatures(BaseEstimator, TransformerMixin):
    # Three extra features from the improved lexicon: positive, negative and overall score.
    def __init__(self, lexicon=None, vocabulary=None):
        self.lexicon = lexicon
        self.vocabulary = vocabulary

    def fit(self, X, y):
        self.lex_ = LexiconClassifier(self.lexicon, self.vocabulary, **LEX_IMPROVED).fit(X, y)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        w = self.lex_.weights_
        n = np.maximum(X.sum(axis=1), 1.0)
        positive = X @ np.clip(w, 0, None) / n
        negative = X @ np.clip(-w, 0, None) / n
        return np.c_[positive, negative, positive - negative]


# ----------------------------------------------------------------------------------------
# Feature views and models
# ----------------------------------------------------------------------------------------
VIEWS = {
    "counts": "Raw word counts, as given",
    "binary": "Is the word present? (1 = yes, 0 = no)",
    "tfidf": "TF-IDF: rare, distinctive words weigh more",
    "sublinear": "Sublinear TF-IDF: 1 + log(count), then TF-IDF",
    "tfidf+lexicon": "TF-IDF plus three lexicon scores",
}


def make_view(name, lexicon, vocabulary):
    # Returns the feature representation ("view") used to describe each review.
    if name == "counts":
        return "passthrough"
    if name == "binary":
        return Binarizer()
    if name == "tfidf":
        return TfidfTransformer()
    if name == "sublinear":
        return TfidfTransformer(sublinear_tf=True)
    if name == "tfidf+lexicon":
        return FeatureUnion([
            ("tfidf", TfidfTransformer()),
            ("lexicon", Pipeline([("lexicon_features", LexiconFeatures(lexicon, vocabulary)),
                                  ("scale", StandardScaler())])),
        ])
    raise ValueError(name)


# For each learning algorithm: its parameter, the values the user can choose, the views it
# accepts, and the final settings chosen in the notebook (Section 4b).
ALGORITHMS = {
    "Naive Bayes": {"param": "alpha", "values": [0.01, 0.03, 0.1, 0.3, 0.5, 1, 2, 5, 10, 20],
                    "views": ["counts", "binary", "tfidf", "sublinear"],
                    "best": ("binary", 10)},
    "SVM": {"param": "C", "values": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3],
            "views": ["counts", "binary", "tfidf", "sublinear", "tfidf+lexicon"],
            "best": ("sublinear", 0.1)},
    "Logistic Regression": {"param": "C", "values": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30],
                            "views": ["counts", "binary", "tfidf", "sublinear", "tfidf+lexicon"],
                            "best": ("sublinear", 1)},
}
LEXICONS = ["Lexicon (original)", "Lexicon (improved)"]
ENSEMBLES = ["Soft voting", "Stacking"]


def make_model(name, data, view=None, value=None):
    # Builds an untrained model from the user's choices.
    lexicon, vocabulary = data["lexicon"], data["vocabulary"]
    if name == "Lexicon (original)":
        return LexiconClassifier(lexicon, vocabulary, **LEX_ORIGINAL)
    if name == "Lexicon (improved)":
        return LexiconClassifier(lexicon, vocabulary, **LEX_IMPROVED)
    if name == "Naive Bayes":
        clf = MultinomialNB(alpha=value)
    elif name == "SVM":
        clf = LinearSVC(C=value, max_iter=20000, random_state=SEED)
    elif name == "Logistic Regression":
        clf = LogisticRegression(C=value, max_iter=5000, random_state=SEED)
    elif name in ENSEMBLES:
        return make_ensemble(name, data)
    else:
        raise ValueError(name)
    return Pipeline([("features", make_view(view, lexicon, vocabulary)), ("clf", clf)])


def make_ensemble(kind, data):
    # The "different views" team from the notebook: each member sees the reviews differently.
    nb = make_model("Naive Bayes", data, "binary", 10)
    svm = make_model("SVM", data, "sublinear", 0.1)
    lr = make_model("Logistic Regression", data, "tfidf+lexicon", 3)
    if kind == "Soft voting":
        # LinearSVC has no probabilities, so it is calibrated for soft voting.
        return VotingClassifier([("nb", nb), ("svm", CalibratedClassifierCV(svm, cv=5)),
                                 ("lr", lr)], voting="soft")
    return StackingClassifier([("nb", nb), ("svm", svm), ("lr", lr)],
                              final_estimator=LogisticRegression(max_iter=5000), cv=5)


def train_and_test(model, data):
    # Trains on the training set and evaluates once on the test set.
    t0 = time.time()
    model.fit(data["X_train"], data["y_train"])
    train_s = time.time() - t0
    t0 = time.time()
    pred = model.predict(data["X_test"])
    predict_s = time.time() - t0
    y = data["y_test"]
    scores = {
        "precision": precision_score(y, pred, average="weighted"),
        "recall": recall_score(y, pred, average="weighted"),
        "F1": f1_score(y, pred, average="weighted"),
        "accuracy": accuracy_score(y, pred),
        "train time (s)": train_s,
        "predict time (s)": predict_s,
    }
    per_class = pd.DataFrame({
        "class": ["positive", "negative"],
        "precision": [precision_score(y, pred, pos_label=c) for c in (1, 0)],
        "recall": [recall_score(y, pred, pos_label=c) for c in (1, 0)],
        "F1": [f1_score(y, pred, pos_label=c) for c in (1, 0)],
    })
    cm = confusion_matrix(y, pred, labels=[1, 0])
    return model, scores, per_class, cm


def positive_probability(model, x):
    # Probability that a review is positive. Models without probabilities (SVM, lexicon)
    # give a decision value, which is squashed into 0-1 with the logistic function.
    x = x.reshape(1, -1)
    if hasattr(model, "predict_proba"):
        try:
            return float(model.predict_proba(x)[0, 1])
        except Exception:
            pass
    return float(1 / (1 + np.exp(-3 * model.decision_function(x)[0])))


def word_contributions(model, x, vocabulary):
    # How much each word in the review pushed the prediction towards positive (+) or
    # negative (-). Available for the single linear models and the lexicon.
    if isinstance(model, LexiconClassifier):
        w = model.weights_
        contrib = x * w
    elif isinstance(model, Pipeline):
        clf = model.named_steps["clf"]
        z = model.named_steps["features"]
        z = x.reshape(1, -1) if z == "passthrough" else z.transform(x.reshape(1, -1))
        z = np.asarray(z.todense() if hasattr(z, "todense") else z).ravel()[:len(vocabulary)]
        if isinstance(clf, MultinomialNB):
            w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        else:
            w = clf.coef_.ravel()[:len(vocabulary)]
        contrib = z * w
    else:
        return None
    present = np.where(x > 0)[0]
    out = pd.DataFrame({"word": [vocabulary[i] for i in present], "push": contrib[present]})
    return out.reindex(out.push.abs().sort_values(ascending=False).index)
