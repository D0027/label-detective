"""Confident-learning label-issue detection (NumPy + scikit-learn only)."""
from __future__ import annotations

import html
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

_URL, _MENTION = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"@\w+")


def clean_text(t) -> str:
    t = _URL.sub(" ", html.unescape(str(t)))
    t = _MENTION.sub(" ", t).replace("#", " ")
    return re.sub(r"\s+", " ", t).strip().lower()


def word_pipe() -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("clf", LogisticRegression(C=4, max_iter=2000))])


def char_pipe() -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=150000)),
                     ("clf", LogisticRegression(C=2, max_iter=2000))])


def oof_probs(texts, y, fast: bool = False, k: int = 5, seed: int = 42, n_jobs: int = 1) -> np.ndarray:
    """Out-of-fold class probabilities: every row is scored by a model that never saw it."""
    y = np.asarray(y)
    counts = np.bincount(y)
    k = int(min(k, counts[counts > 0].min()))
    if k < 2:
        raise ValueError("Every class needs at least 2 examples.")
    pipes = (word_pipe,) if fast else (word_pipe, char_pipe)
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    return np.mean([cross_val_predict(p(), np.asarray(texts, dtype=object), y, cv=skf, method="predict_proba", n_jobs=n_jobs)
                    for p in pipes], 0)


def find_label_issues(P: np.ndarray, y: np.ndarray) -> dict:
    """Confident learning (Northcutt et al.): confident joint + prune-by-noise-rate."""
    y = np.asarray(y)
    N, K = P.shape
    counts = np.bincount(y, minlength=K)
    t = np.array([P[y == j, j].mean() if (y == j).any() else 1.0 for j in range(K)])
    mask = P >= t
    has = mask.any(1)
    j_star = np.where(mask, P, -1).argmax(1)
    C = np.array([[np.sum(has & (y == i) & (j_star == j)) for j in range(K)] for i in range(K)], dtype=float)
    rows = C.sum(1, keepdims=True)
    C_cal = np.divide(C, rows, out=np.zeros_like(C), where=rows > 0) * counts[:, None]
    P_other = P.copy()
    P_other[np.arange(N), y] = -1
    suggested = P_other.argmax(1)
    margin = P_other.max(1) - P[np.arange(N), y]          # higher = more likely mislabelled
    issues = np.zeros(N, bool)
    for i in range(K):
        for j in range(K):
            n = int(round(C_cal[i, j])) if i != j else 0
            if n > 0:
                idx = np.where(y == i)[0]
                issues[idx[np.argsort(-(P[idx, j] - P[idx, i]))[:n]]] = True
    return {"issues": issues, "suggested": suggested, "margin": margin, "C": C, "C_cal": C_cal, "thresholds": t}


def inject_noise(y: np.ndarray, rate: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Flip `rate` of the labels to a random *other* class. Returns new labels and the flip mask."""
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    K = int(y.max()) + 1
    y2, flip = y.copy(), rng.rand(len(y)) < rate
    for i in np.where(flip)[0]:
        y2[i] = rng.choice([c for c in range(K) if c != y[i]])
    return y2, flip


def det_scores(flag: np.ndarray, truth: np.ndarray) -> tuple[float, float, float]:
    p, r, f, _ = precision_recall_fscore_support(truth, flag, average="binary", zero_division=0)
    return float(p), float(r), float(f)
