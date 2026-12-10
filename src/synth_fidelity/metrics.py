"""Low-level fidelity metrics.

These are direct ports of the finite-sample implementations used in the
held-out survey-synthesis experiment (``scripts/heldout_metrics/metrics.py``).
All functions operate on integer-coded categorical matrices.
"""
from __future__ import annotations

import bz2
import lzma
import struct

import numpy as np
from sklearn.tree import DecisionTreeClassifier

FLOOR = 1e-8


def framed(x: np.ndarray) -> bytes:
    """Serialize a code matrix as uint16 little-endian, framed by its byte count."""
    payload = np.ascontiguousarray(x, dtype="<u2").tobytes()
    return struct.pack("<Q", len(payload)) + payload


def _compress(data: bytes, compressor: str) -> bytes:
    if compressor == "lzma":
        return lzma.compress(data, format=lzma.FORMAT_XZ, preset=6)
    if compressor == "bz2":
        return bz2.compress(data, compresslevel=9)
    raise ValueError(f"Unknown compressor {compressor!r}; use 'lzma' or 'bz2'.")


def ncd(a: np.ndarray, b: np.ndarray, compressor: str = "lzma") -> tuple[float, float, float]:
    """Symmetrised normalised compression distance between two code matrices.

    Returns ``(mean, ab, ba)`` where ``ab``/``ba`` are the two concatenation orders.
    """
    pa, pb = framed(a), framed(b)
    la, lb = len(_compress(pa, compressor)), len(_compress(pb, compressor))
    ab = (len(_compress(pa + pb, compressor)) - min(la, lb)) / max(la, lb)
    ba = (len(_compress(pb + pa, compressor)) - min(la, lb)) / max(la, lb)
    return float((ab + ba) / 2), float(ab), float(ba)


def fit_conditional(x, target, predictors, missing_code, depth, seed):
    """Fit a CART model of column ``target`` given ``predictors``."""
    selected = x[:, target] != missing_code
    if not selected.any():
        return None
    model = DecisionTreeClassifier(
        max_depth=depth,
        min_samples_leaf=10,
        max_features=min(64, len(predictors)),
        random_state=seed,
    )
    model.fit(x[selected][:, predictors], x[selected, target])
    return model


def probabilities(model, x, predictors, categories, floor=FLOOR):
    """Floored, renormalised class probabilities over the full category grid."""
    if model is None:
        return np.full((len(x), len(categories)), 1 / len(categories), dtype=np.float32)
    raw = model.predict_proba(x[:, predictors]).astype(np.float32)
    result = np.full((len(x), len(categories)), floor, dtype=np.float32)
    result[:, np.searchsorted(categories, model.classes_)] = np.maximum(raw, floor)
    result /= result.sum(axis=1, keepdims=True)
    return result


def alignment(prob, observed, categories, missing_code):
    """MAP alignment: probability of the observed value relative to the mode."""
    valid = observed != missing_code
    result = np.zeros(len(observed))
    ix = np.searchsorted(categories, observed[valid])
    result[valid] = prob[np.flatnonzero(valid), ix] / prob[valid].max(axis=1)
    return result, valid


def conditional_tv(p: np.ndarray, q: np.ndarray) -> float:
    """Mean row-wise total-variation distance between two probability matrices."""
    return float(np.abs(p - q).sum(axis=1).mean() / 2)
