"""Compare real and synthetic categorical data against a real-vs-real baseline."""
import warnings

import numpy as np
import pandas as pd

from .metrics import alignment, conditional_tv, fit, ncd, probabilities
from .report import BASELINE, FidelityReport

SEED = 20261117
OTHER = "__OTHER__"


def _load(data, missing):
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.read_csv(data, dtype=str, keep_default_na=False)
    frame.columns = [str(c) for c in frame.columns]
    return frame.fillna("").astype(str).replace(dict.fromkeys(missing, ""))


def compare(real, synthetic, *, real_holdout=None, missing_tokens=("",),
            depth=8, ncd_rows=128, ncd_iterations=20, max_categories=20, seed=SEED):
    """Score synthetic data against real data and a real-vs-real baseline.

    real, synthetic, real_holdout: DataFrames or CSV paths. ``synthetic`` can also be
    a ``{name: data}`` mapping to compare several methods. If ``real_holdout`` (rows
    the generator never saw) is omitted, ``real`` is split in half at random.
    """
    missing = list(missing_tokens)
    if not isinstance(synthetic, dict):
        synthetic = {"synthetic": synthetic}
    synth = {str(k): _load(v, missing) for k, v in synthetic.items()}
    real_df = _load(real, missing)

    if real_holdout is None:
        perm = np.random.default_rng(seed).permutation(len(real_df))
        train, ref = real_df.iloc[perm[: len(perm) // 2]], real_df.iloc[perm[len(perm) // 2:]]
    else:
        train, ref = real_df, _load(real_holdout, missing)
    if min(len(train), len(ref)) < 20:
        raise ValueError("At least 20 real training rows and 20 reference rows are required.")

    for name, f in synth.items():
        absent = [c for c in train.columns if c not in f.columns]
        if absent:
            warnings.warn(f"{name!r} lacks {len(absent)} real column(s); they are skipped: {absent[:10]}")
    columns = [c for c in train.columns if train[c].nunique() > 1 and all(c in f for f in synth.values())]
    if len(columns) < 2:
        raise ValueError("Need at least two varying columns shared by the real and synthetic data.")
    frames = {"train": train[columns], "ref": ref[columns], **{n: f[columns] for n, f in synth.items()}}

    # Encode with the training vocabulary; rare levels -> __OTHER__, unseen levels -> extra code.
    coded, blank = {k: [] for k in frames}, {k: [] for k in frames}
    sizes = []
    for c in columns:
        counts = frames["train"][c][frames["train"][c] != ""].value_counts()
        keep = None
        if len(counts) > max_categories:
            keep = set(sorted(counts.index, key=lambda k: (-counts[k], k))[: max_categories - 1])
        vals = {k: f[c].where((f[c] == "") | f[c].isin(keep), OTHER) if keep else f[c]
                for k, f in frames.items()}
        vocab = np.unique(vals["train"].to_numpy())
        sizes.append(len(vocab) + 1)
        for k, v in vals.items():
            v = v.to_numpy()
            codes = np.searchsorted(vocab, v)
            codes[~np.isin(v, vocab)] = len(vocab)
            coded[k].append(codes)
            blank[k].append(v == "")
    x = {k: np.column_stack(v).astype(np.int32) for k, v in coded.items()}
    blank = {k: np.column_stack(v) for k, v in blank.items()}
    t, r = x.pop("train"), x.pop("ref")
    blank.pop("train")
    syn = x
    names = list(syn)

    # Equal-count conditional fits: two disjoint real halves vs each synthetic set.
    nf = min(len(t) // 2, *(len(s) for s in syn.values()))
    perm = np.random.default_rng(seed + 3000).permutation(len(t))
    real_a, real_b = t[perm[:nf]], t[perm[nf: 2 * nf]]
    syn_fit = {n: s[np.random.default_rng(seed + 4000 + i).permutation(len(s))[:nf]]
               for i, (n, s) in enumerate(syn.items())}

    evaluated = {BASELINE: r, **syn}
    blank[BASELINE] = blank.pop("ref")
    map_sum = {k: np.zeros(len(v)) for k, v in evaluated.items()}
    map_cnt = {k: np.zeros(len(v)) for k, v in evaluated.items()}
    cond = {k: [] for k in evaluated}
    for j in range(len(columns)):
        pred = np.delete(np.arange(len(columns)), j)
        phi = fit(t, j, pred, depth, seed + j)
        for k, v in evaluated.items():
            valid = ~blank[k][:, j]
            map_sum[k] += np.where(valid, alignment(probabilities(phi, v, pred, sizes[j]), v[:, j]), 0)
            map_cnt[k] += valid
        pa = probabilities(fit(real_a, j, pred, depth, seed + j), r, pred, sizes[j])
        pb = probabilities(fit(real_b, j, pred, depth, seed + j), r, pred, sizes[j])
        cond[BASELINE].append(conditional_tv(pa, pb))
        for n in names:
            cond[n].append(conditional_tv(pa, probabilities(fit(syn_fit[n], j, pred, depth, seed + j), r, pred, sizes[j])))

    # Compression distance: real-vs-real baseline vs real-vs-synthetic, resampled.
    hc = min(ncd_rows, len(r) // 2, *(len(s) for s in syn.values()))
    ncds = {k: [] for k in evaluated}
    for it in range(ncd_iterations):
        rng = np.random.default_rng(seed + 100 + it)
        order = rng.permutation(len(r))
        aa, bb = r[order[:hc]][rng.permutation(hc)], r[order[hc: 2 * hc]][rng.permutation(hc)]
        ncds[BASELINE].append(ncd(aa, bb))
        for n in names:
            pick = np.random.default_rng(seed + 1000 + it).permutation(len(syn[n]))[:hc]
            ncds[n].append(ncd(aa, syn[n][pick]))

    keys = [*names, BASELINE]
    with np.errstate(invalid="ignore"):
        maps = [np.nanmean(map_sum[k] / map_cnt[k]) for k in keys]
    raw = pd.DataFrame({
        "MAP alignment": maps,
        "LZMA NCD": [np.mean(ncds[k]) for k in keys],
        "Conditional agreement": [1 - np.mean(cond[k]) for k in keys],
    }, index=pd.Index(keys, name="method"))
    return FidelityReport(raw)
