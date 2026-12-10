"""Metrics ported from the held-out survey-synthesis experiment."""
import lzma
import struct

import numpy as np
from sklearn.tree import DecisionTreeClassifier

FLOOR = 1e-8


def _size(x):
    payload = np.ascontiguousarray(x, dtype="<u2").tobytes()
    return struct.pack("<Q", len(payload)) + payload


def ncd(a, b):
    """Symmetrised LZMA normalised compression distance between two code matrices."""
    pa, pb = _size(a), _size(b)
    c = lambda d: len(lzma.compress(d, format=lzma.FORMAT_XZ, preset=6))
    la, lb = c(pa), c(pb)
    return ((c(pa + pb) - min(la, lb)) + (c(pb + pa) - min(la, lb))) / (2 * max(la, lb))


def fit(x, target, predictors, depth, seed):
    model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=10,
                                   max_features=min(64, len(predictors)), random_state=seed)
    return model.fit(x[:, predictors], x[:, target])


def probabilities(model, x, predictors, n_categories):
    """Floored, renormalised probabilities over the full category grid."""
    out = np.full((len(x), n_categories), FLOOR, dtype=np.float32)
    out[:, model.classes_] = np.maximum(model.predict_proba(x[:, predictors]), FLOOR)
    return out / out.sum(axis=1, keepdims=True)


def alignment(prob, observed):
    """MAP alignment: P(observed value) / P(most likely value), per row."""
    return prob[np.arange(len(observed)), observed] / prob.max(axis=1)


def conditional_tv(p, q):
    return float(np.abs(p - q).sum(axis=1).mean() / 2)
