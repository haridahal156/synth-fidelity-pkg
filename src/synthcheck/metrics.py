"""Fidelity metrics on integer-coded categorical data."""
import lzma
import os
import struct
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import lsm
import numpy as np
import pandas as pd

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


@contextmanager
def _quiet():
    """Hide the LSM trainer's stdout message, which names a temporary folder. Errors go to stderr and still show."""
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)


def _labels(x, blank):
    """Codes as plain text labels for lsmkit; a missing cell is an empty string."""
    return np.where(blank, "", np.char.add("c", x.astype(str)))


@contextmanager
def fit(x, blank, alpha=0.1, threads=4):
    """Train one Large Science Model: a conditional distribution for every column given all the others.

    x: integer codes, blank: True where a cell is missing. Training is deterministic.
    Use as ``with fit(...) as model``: the model's files are removed when the block ends.
    """
    with tempfile.TemporaryDirectory(prefix="synthcheck-") as tmp:
        csv = Path(tmp) / "train.csv"
        pd.DataFrame(_labels(x, blank), columns=[f"v{j}" for j in range(x.shape[1])]).to_csv(csv, index=False)
        with _quiet():
            path = lsm.fit(csv, Path(tmp) / "model", alpha=alpha, threads=threads, subset_mode="auto")
        with lsm.Model(path) as model:
            yield model


def probabilities(model, x, blank, sizes, threads=4, chunk=200):
    """Conditional probabilities of every column given the others, for each row of ``x``.

    Returns one (rows, categories) array per column, floored and renormalised over the
    full category grid. A column's own value is never used to predict it, and missing or
    unseen predictor values are marginalised by lsmkit. A column with no observed values
    in the training data has no model and gets a uniform distribution.
    """
    out = [np.full((len(x), k), FLOOR) for k in sizes]
    rows = _labels(x, blank).tolist()
    for start in range(0, len(rows), chunk):
        for i, row in enumerate(model.predict_distributions_batch(rows[start:start + chunk], threads=threads), start):
            for j, dist in enumerate(row):
                for label, p in (dist or {}).items():
                    out[j][i, int(label[1:])] = max(p, FLOOR)
    return [p / p.sum(axis=1, keepdims=True) for p in out]


def alignment(prob, observed):
    """MAP alignment: P(observed value) / P(most likely value), per row."""
    return prob[np.arange(len(observed)), observed] / prob.max(axis=1)


def conditional_tv(p, q):
    return float(np.abs(p - q).sum(axis=1).mean() / 2)
