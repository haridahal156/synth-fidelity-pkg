"""Usage: synth-fidelity REAL SYNTH [NAME=SYNTH ...] [-o OUT] [--holdout CSV]"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from . import compare  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(prog="synth-fidelity")
    p.add_argument("real", help="Real data CSV.")
    p.add_argument("synthetic", nargs="+", help="Synthetic CSV(s), optionally NAME=PATH.")
    p.add_argument("-o", "--output", default="fidelity_results")
    p.add_argument("--holdout", help="Real rows the generator never saw (optional).")
    p.add_argument("--missing", nargs="*", default=[""], help="Labels meaning missing.")
    a = p.parse_args(argv)
    synthetic = {}
    for item in a.synthetic:
        name, _, path = item.rpartition("=")
        synthetic[name or Path(path).stem] = path
    report = compare(a.real, synthetic, real_holdout=a.holdout, missing_tokens=a.missing)
    print(report.table.round(4).to_string())
    print(f"\nSaved to {report.save(a.output).resolve()}")
