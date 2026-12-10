"""Compare real and synthetic categorical data against a real-vs-real baseline."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import alignment, conditional_tv, fit, ncd, probabilities
from .report import BASELINE, FidelityReport

SEED = 20261117
OTHER = "__OTHER__"
MAX_SYNTHETIC = 5


def _load(data, missing):
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.read_csv(data, dtype=str, keep_default_na=False)
    frame.columns = [str(c) for c in frame.columns]
    return frame.fillna("").astype(str).replace(dict.fromkeys(missing, ""))


def _named(synthetic):
    """One dataset, a list of datasets, or a {name: dataset} dict -> {name: dataset}."""
    if isinstance(synthetic, dict):
        items = list(synthetic.items())
    else:
        items = synthetic if isinstance(synthetic, (list, tuple)) else [synthetic]
        single = len(items) == 1
        items = [(Path(d).stem if isinstance(d, (str, Path)) else ("synthetic" if single else f"synthetic {i + 1}"), d)
                 for i, d in enumerate(items)]
    if not 1 <= len(items) <= MAX_SYNTHETIC:
        raise ValueError(f"Give between 1 and {MAX_SYNTHETIC} synthetic datasets (got {len(items)}).")
    names, out = set(), {}
    for name, data in items:
        name, base, k = str(name), str(name), 2
        while name in names or name in (BASELINE, "train"):
            name, k = f"{base} ({k})", k + 1
        names.add(name)
        out[name] = data
    return out


def compare(real, synthetic, output="synthcheck_results", *, show=True, missing_tokens=("",),
            depth=8, ncd_rows=128, ncd_iterations=20, max_categories=20, seed=SEED):
    """Score synthetic data against real data and a real-vs-real baseline.

    One call does everything: prints the comparison table, shows the radar and bar
    plots (in Jupyter), and saves the table and plots to ``output`` (``None`` to skip).

    real: a DataFrame or CSV path. synthetic: one DataFrame or CSV path, a list of up to
    5 of them, or a {name: data} dict. The real data is split in half at random: one
    half fits the evaluators, the other is the reference for the real baseline.
    """
    missing = list(missing_tokens)
    synth = {n: _load(d, missing) for n, d in _named(synthetic).items()}
    names = list(synth)
    real_df = _load(real, missing)

    perm = np.random.default_rng(seed).permutation(len(real_df))
    train, ref = real_df.iloc[perm[: len(perm) // 2]], real_df.iloc[perm[len(perm) // 2:]]
    if min(len(train), len(ref)) < 20:
        raise ValueError("At least 20 real training rows and 20 reference rows are required.")

    for n, f in synth.items():
        absent = [c for c in train.columns if c not in f.columns]
        if absent:
            warnings.warn(f"{n!r} lacks {len(absent)} real column(s); they are skipped: {absent[:10]}")
    columns = [c for c in train.columns if train[c].nunique() > 1 and all(c in f for f in synth.values())]
    if len(columns) < 2:
        raise ValueError("Need at least two varying columns shared by the real and synthetic data.")
    frames = {"train": train[columns], BASELINE: ref[columns], **{n: f[columns] for n, f in synth.items()}}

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
    t, r = x.pop("train"), x[BASELINE]

    # Equal-count conditional fits: two disjoint real halves vs each synthetic dataset.
    nf = min(len(t) // 2, *(len(x[n]) for n in names))
    perm = np.random.default_rng(seed + 3000).permutation(len(t))
    real_a, real_b = t[perm[:nf]], t[perm[nf: 2 * nf]]
    syn_fit = {n: x[n][np.random.default_rng(seed + 4000).permutation(len(x[n]))[:nf]] for n in names}

    map_sum = {k: np.zeros(len(v)) for k, v in x.items()}
    map_cnt = {k: np.zeros(len(v)) for k, v in x.items()}
    cond = {k: [] for k in x}
    for j in range(len(columns)):
        pred = np.delete(np.arange(len(columns)), j)
        phi = fit(t, j, pred, depth, seed + j)
        for k, v in x.items():
            valid = ~blank[k][:, j]
            map_sum[k] += np.where(valid, alignment(probabilities(phi, v, pred, sizes[j]), v[:, j]), 0)
            map_cnt[k] += valid
        pa = probabilities(fit(real_a, j, pred, depth, seed + j), r, pred, sizes[j])
        pb = probabilities(fit(real_b, j, pred, depth, seed + j), r, pred, sizes[j])
        cond[BASELINE].append(conditional_tv(pa, pb))
        for n in names:
            cond[n].append(conditional_tv(pa, probabilities(fit(syn_fit[n], j, pred, depth, seed + j), r, pred, sizes[j])))

    # Compression distance: real-vs-real baseline vs real-vs-synthetic, resampled.
    hc = min(ncd_rows, len(r) // 2, *(len(x[n]) for n in names))
    ncds = {k: [] for k in x}
    for it in range(ncd_iterations):
        rng = np.random.default_rng(seed + 100 + it)
        order = rng.permutation(len(r))
        aa, bb = r[order[:hc]][rng.permutation(hc)], r[order[hc: 2 * hc]][rng.permutation(hc)]
        ncds[BASELINE].append(ncd(aa, bb))
        for n in names:
            pick = np.random.default_rng(seed + 1000 + it).permutation(len(x[n]))[:hc]
            ncds[n].append(ncd(aa, x[n][pick]))

    keys = [*names, BASELINE]
    with np.errstate(invalid="ignore"):
        maps = [np.nanmean(map_sum[k] / map_cnt[k]) for k in keys]
    raw = pd.DataFrame({
        "MAP alignment": maps,
        "LZMA NCD": [np.mean(ncds[k]) for k in keys],
        "Conditional agreement": [1 - np.mean(cond[k]) for k in keys],
    }, index=pd.Index(keys, name="data"))
    report = FidelityReport(raw)
    if show:
        report.show()
    if output:
        print(f"Results saved to {report.save(output).resolve()}")
    return report
