"""Loading, cleaning and encoding of categorical tables."""
from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from typing import Iterable, Mapping, Union

import numpy as np
import pandas as pd

TableLike = Union[pd.DataFrame, str, PathLike]
OTHER = "__OTHER__"


def load_table(data: TableLike) -> pd.DataFrame:
    """Return ``data`` as an all-string DataFrame (CSV paths are read with ``dtype=str``)."""
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    else:
        frame = pd.read_csv(data, dtype=str, keep_default_na=False)
    frame.columns = [str(c) for c in frame.columns]
    return frame.astype(object).where(frame.notna(), "").astype(str)


def clean(frame: pd.DataFrame, drop: Iterable[str], missing: Iterable[str]) -> pd.DataFrame:
    """Drop columns and map every missing token to the empty string."""
    drop = [c for c in drop if c in frame.columns]
    return frame.drop(columns=drop).replace(dict.fromkeys(list(missing), ""))


def normalise_synthetic(synthetic) -> dict[str, TableLike]:
    """Accept one table or a ``{name: table}`` mapping."""
    if isinstance(synthetic, Mapping):
        if not synthetic:
            raise ValueError("Provide at least one synthetic dataset.")
        return {str(k): v for k, v in synthetic.items()}
    return {"synthetic": synthetic}


def group_rare(train: pd.DataFrame, frames: list[pd.DataFrame], max_categories: int, n_real: int = 2):
    """Collapse high-cardinality columns to their most frequent training levels.

    Mirrors the experiment: a column with more than ``max_categories`` non-blank
    training levels keeps the ``max_categories - 1`` most frequent ones and maps
    the remainder to ``__OTHER__``. Blanks are always kept.
    """
    out = [f.copy() for f in frames]
    for col in train.columns:
        nonblank = train[col][train[col].ne("")]
        if nonblank.nunique() <= max_categories:
            continue
        counts = nonblank.value_counts()
        keep = sorted(counts.index, key=lambda k: (-int(counts[k]), k))[: max_categories - 1]
        for i, f in enumerate(out):
            if i < n_real and OTHER in set(f[col]):
                raise ValueError(f"{col!r} contains the reserved grouping label {OTHER}.")
            f[col] = f[col].where(f[col].eq("") | f[col].isin(keep), OTHER)
    return out


@dataclass
class Schema:
    """Training-only vocabulary; unseen values get one reserved code per column."""

    columns: list[str]
    vocab: list[np.ndarray]

    @classmethod
    def from_training(cls, train: pd.DataFrame) -> "Schema":
        return cls(list(train.columns), [np.unique(train[c].to_numpy()) for c in train.columns])

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        cols = []
        for c, v in zip(self.columns, self.vocab):
            values = frame[c].to_numpy()
            codes = np.searchsorted(v, values)
            codes[~np.isin(values, v)] = len(v)
            cols.append(codes)
        return np.column_stack(cols).astype(np.int32)

    def categories(self, j: int) -> np.ndarray:
        return np.arange(len(self.vocab[j]) + 1)
