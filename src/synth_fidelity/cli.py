"""Usage: synth-fidelity REAL SYNTHETIC [-o OUT] [--holdout CSV]"""
import argparse

import matplotlib

matplotlib.use("Agg")

from . import compare  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(prog="synth-fidelity")
    p.add_argument("real", help="Real data CSV.")
    p.add_argument("synthetic", help="Synthetic data CSV.")
    p.add_argument("-o", "--output", default="fidelity_results")
    p.add_argument("--holdout", help="Real rows the generator never saw (optional).")
    p.add_argument("--missing", nargs="*", default=[""], help="Labels meaning missing.")
    a = p.parse_args(argv)
    report = compare(a.real, a.synthetic, real_holdout=a.holdout, missing_tokens=a.missing)
    print(report.table.round(4).to_string())
    print(f"\nSaved to {report.save(a.output).resolve()}")
