"""Usage: synthcheck REAL.csv SYNTHETIC.csv [-o OUTPUT_DIR]"""
import argparse

import matplotlib

matplotlib.use("Agg")

from . import compare  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(prog="synthcheck", description="Compare synthetic data with real data.")
    p.add_argument("real", help="Real data CSV.")
    p.add_argument("synthetic", help="Synthetic data CSV.")
    p.add_argument("-o", "--output", default="synthcheck_results", help="Output folder.")
    p.add_argument("--missing", nargs="*", default=[""], help="Labels meaning missing.")
    a = p.parse_args(argv)
    compare(a.real, a.synthetic, a.output, missing_tokens=a.missing)
