"""Command-line entry point: ``synth-fidelity REAL SYNTH [SYNTH ...] -o OUT``."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import compare


def _parse_synthetic(items):
    out = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep:
            name, path = Path(item).stem, item
        if name in out:
            raise SystemExit(f"Duplicate synthetic dataset name {name!r}; use NAME=PATH.")
        out[name] = path
    return out


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="synth-fidelity",
        description="Compare synthetic data with real data and a real-vs-real baseline; "
        "writes a radar plot, a bar plot and comparison tables.",
    )
    p.add_argument("real", help="Real data CSV.")
    p.add_argument("synthetic", nargs="+", help="Synthetic CSV(s), optionally NAME=PATH.")
    p.add_argument("-o", "--output", default="fidelity_results", help="Output directory.")
    p.add_argument("--holdout", help="Real rows the generator never saw (optional).")
    p.add_argument("--drop", nargs="*", default=[], help="Columns to drop.")
    p.add_argument("--missing", nargs="*", default=[""], help="Labels meaning missing.")
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--compressor", choices=["lzma", "bz2"], default="lzma")
    p.add_argument("--ncd-rows", type=int, default=128)
    p.add_argument("--ncd-iterations", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261117)
    p.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    report = compare(
        a.real, _parse_synthetic(a.synthetic), real_holdout=a.holdout,
        drop_columns=a.drop, missing_tokens=a.missing, depth=a.depth,
        compressor=a.compressor, ncd_rows=a.ncd_rows, ncd_iterations=a.ncd_iterations,
        seed=a.seed, verbose=not a.quiet,
    )
    out = report.save(a.output)
    print(report)
    print(f"\nResults written to {out.resolve()}")


if __name__ == "__main__":
    main()
