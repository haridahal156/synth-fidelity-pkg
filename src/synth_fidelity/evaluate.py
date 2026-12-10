"""Compare real and synthetic categorical data against a real-vs-real baseline."""
from __future__ import annotations

import warnings
from typing import Iterable, Mapping, Optional, Union

import numpy as np
import pandas as pd

from .data import Schema, TableLike, clean, group_rare, load_table, normalise_synthetic
from .metrics import alignment, conditional_tv, fit_conditional, ncd, probabilities
from .report import BASELINE, FidelityReport

SEED = 20261117
AXES = ["MAP alignment", "NCD", "Conditional agreement"]


def compare(
    real: TableLike,
    synthetic: Union[TableLike, Mapping[str, TableLike]],
    *,
    real_holdout: Optional[TableLike] = None,
    drop_columns: Iterable[str] = (),
    missing_tokens: Iterable[str] = ("",),
    depth: int = 8,
    compressor: str = "lzma",
    ncd_rows: int = 128,
    ncd_iterations: int = 20,
    max_categories: int = 20,
    seed: int = SEED,
    verbose: bool = False,
) -> FidelityReport:
    """Score synthetic data against real data and a real-vs-real baseline.

    Parameters
    ----------
    real
        Real data: a DataFrame or a CSV path. All values are treated as categories.
    synthetic
        One synthetic dataset (DataFrame or CSV path), or a ``{name: dataset}``
        mapping to compare several methods side by side.
    real_holdout
        Optional real rows the generator never saw. When given, ``real`` is the
        generator's training data and ``real_holdout`` the excluded reference.
        When omitted, ``real`` is split in half at random.
    drop_columns, missing_tokens
        Columns to drop and exact labels that mean "missing".
    depth
        Maximum depth of the CART conditional models.
    compressor
        ``"lzma"`` (default) or ``"bz2"`` for the compression distance.
    ncd_rows, ncd_iterations
        Rows per side and number of resampling iterations for NCD.
    max_categories
        Columns with more levels than this keep their top ``max_categories - 1``
        training levels and group the rest as ``__OTHER__``.

    Returns
    -------
    FidelityReport
        Holds the comparison table and draws the radar and bar plots.
    """
    log = print if verbose else (lambda *a, **k: None)
    real_df = clean(load_table(real), drop_columns, missing_tokens)
    synth = {
        name: clean(load_table(s), drop_columns, missing_tokens)
        for name, s in normalise_synthetic(synthetic).items()
    }
    if BASELINE in synth:
        raise ValueError(f"{BASELINE!r} is reserved for the real baseline; rename that dataset.")

    # Real split into evaluator-training (t) and excluded reference (r) partitions.
    if real_holdout is not None:
        train_df = real_df.reset_index(drop=True)
        ref_df = clean(load_table(real_holdout), drop_columns, missing_tokens)
        _check_columns(train_df, ref_df, "real_holdout")
        ref_df = ref_df[train_df.columns].reset_index(drop=True)
    else:
        perm = np.random.default_rng(seed).permutation(len(real_df))
        half = len(real_df) // 2
        train_df = real_df.iloc[perm[:half]].reset_index(drop=True)
        ref_df = real_df.iloc[perm[half:]].reset_index(drop=True)
    if len(train_df) < 20 or len(ref_df) < 20:
        raise ValueError("At least 20 real training rows and 20 reference rows are required.")

    for name, frame in synth.items():
        if len(frame) < 2:
            raise ValueError(f"Synthetic dataset {name!r} needs at least 2 rows.")

    shared = _shared_columns(train_df, synth)
    columns = [c for c in shared if train_df[c].nunique() > 1]
    if len(columns) < 2:
        raise ValueError("The real training data needs at least two varying columns.")
    names = list(synth)
    frames = group_rare(
        train_df[columns],
        [train_df[columns], ref_df[columns], *(synth[n][columns] for n in names)],
        max_categories,
    )
    train_df, ref_df, syn_frames = frames[0], frames[1], dict(zip(names, frames[2:]))

    schema = Schema.from_training(train_df)
    t, r = schema.encode(train_df), schema.encode(ref_df)
    syn = {n: schema.encode(f) for n, f in syn_frames.items()}
    blank_r = ref_df.eq("").to_numpy()
    blank_s = {n: f.eq("").to_numpy() for n, f in syn_frames.items()}
    p = len(columns)
    unseen = {n: float((syn[n] == np.array([len(v) for v in schema.vocab])).mean()) for n in names}

    # Equal-count conditional fits: two disjoint real halves vs each synthetic set.
    nf = min(len(t) // 2, *(len(s) for s in syn.values()))
    fit_perm = np.random.default_rng(seed + 3000).permutation(len(t))
    real_a, real_b = t[fit_perm[:nf]], t[fit_perm[nf : 2 * nf]]
    syn_fit = {
        n: s[np.random.default_rng(seed + 4000 + i).permutation(len(s))[:nf]]
        for i, (n, s) in enumerate(syn.items())
    }

    log(f"MAP alignment and conditional agreement over {p} columns ...")
    map_sum = {k: np.zeros(len(x)) for k, x in [(BASELINE, r), *syn.items()]}
    map_cnt = {k: np.zeros(len(x)) for k, x in [(BASELINE, r), *syn.items()]}
    cond = {k: [] for k in [BASELINE, *names]}
    for j in range(p):
        predictors = np.delete(np.arange(p), j)
        cats = schema.categories(j)
        phi = fit_conditional(t, j, predictors, -1, depth, seed + j)
        pr = probabilities(phi, r, predictors, cats)
        a, _ = alignment(pr, r[:, j], cats, -1)
        valid = ~blank_r[:, j]
        map_sum[BASELINE] += np.where(valid, a, 0)
        map_cnt[BASELINE] += valid
        for n in names:
            ps = probabilities(phi, syn[n], predictors, cats)
            a, _ = alignment(ps, syn[n][:, j], cats, -1)
            valid = ~blank_s[n][:, j]
            map_sum[n] += np.where(valid, a, 0)
            map_cnt[n] += valid

        # Conditional TV on the excluded reference contexts.
        pa = probabilities(fit_conditional(real_a, j, predictors, -1, depth, seed + j), r, predictors, cats)
        pb = probabilities(fit_conditional(real_b, j, predictors, -1, depth, seed + j), r, predictors, cats)
        cond[BASELINE].append(conditional_tv(pa, pb))
        for n in names:
            psi = fit_conditional(syn_fit[n], j, predictors, -1, depth, seed + j)
            cond[n].append(conditional_tv(pa, probabilities(psi, r, predictors, cats)))
        if verbose and (j + 1) % 50 == 0:
            log(f"  column {j + 1}/{p}")

    map_score = {}
    for k in map_sum:
        rows = np.divide(map_sum[k], map_cnt[k], out=np.full_like(map_sum[k], np.nan), where=map_cnt[k] > 0)
        map_score[k] = float(np.nanmean(rows)) if np.isfinite(rows).any() else float("nan")

    # Compression distance: real-vs-real baseline vs real-vs-synthetic, resampled.
    log("Compression distance ...")
    hc = min(ncd_rows, len(r) // 2, *(len(s) for s in syn.values()))
    ncd_vals = {k: [] for k in [BASELINE, *names]}
    for it in range(ncd_iterations):
        rng = np.random.default_rng(seed + 100 + it)
        order = rng.permutation(len(r))
        aa = r[order[:hc]][rng.permutation(hc)]
        bb = r[order[hc : 2 * hc]][rng.permutation(hc)]
        ncd_vals[BASELINE].append(ncd(aa, bb, compressor)[0])
        for n in names:
            pick = np.random.default_rng(seed + 1000 + it).permutation(len(syn[n]))[:hc]
            ncd_vals[n].append(ncd(aa, syn[n][pick], compressor)[0])

    keys = [*names, BASELINE]
    raw = pd.DataFrame(
        {
            AXES[0]: [map_score[k] for k in keys],
            AXES[1]: [float(np.mean(ncd_vals[k])) for k in keys],
            AXES[2]: [1 - float(np.mean(cond[k])) for k in keys],
        },
        index=pd.Index(keys, name="method"),
    )
    details = pd.DataFrame(
        {
            "Mean conditional TV": [float(np.mean(cond[k])) for k in keys],
            "NCD std": [float(np.std(ncd_vals[k])) for k in keys],
            "Rows": [len(syn[k]) if k != BASELINE else len(r) for k in keys],
            "Unseen-category cell fraction": [unseen.get(k, 0.0) for k in keys],
        },
        index=raw.index,
    )
    settings = dict(
        columns=p, real_training_rows=len(t), real_reference_rows=len(r),
        conditional_fit_rows=nf, ncd_rows_per_side=hc, ncd_iterations=ncd_iterations,
        depth=depth, compressor=compressor, seed=seed,
        split="provided holdout" if real_holdout is not None else "random half split",
    )
    return FidelityReport(raw=raw, details=details, settings=settings, compressor=compressor)


def _shared_columns(real: pd.DataFrame, synth: dict) -> list:
    """Real columns present in every synthetic set; warn about the rest."""
    shared = [c for c in real.columns if all(c in f.columns for f in synth.values())]
    for name, f in synth.items():
        absent = [c for c in real.columns if c not in f.columns]
        if absent:
            varying = [c for c in absent if real[c].nunique() > 1]
            warnings.warn(
                f"{name!r} lacks {len(absent)} real column(s) ({len(varying)} of them vary in the "
                f"real data); they are left out of the comparison: {absent[:10]}"
            )
        extra = [c for c in f.columns if c not in real.columns]
        if extra:
            warnings.warn(f"{name!r} has columns not in the real data; ignoring {extra[:10]}")
    if not shared:
        raise ValueError("The real and synthetic data share no columns.")
    return shared


def _check_columns(reference: pd.DataFrame, other: pd.DataFrame, name: str) -> None:
    missing = [c for c in reference.columns if c not in other.columns]
    if missing:
        raise ValueError(f"{name!r} is missing columns present in the real data: {missing[:10]}")
    extra = [c for c in other.columns if c not in reference.columns]
    if extra:
        warnings.warn(f"{name!r} has columns not in the real data; ignoring {extra[:10]}")
