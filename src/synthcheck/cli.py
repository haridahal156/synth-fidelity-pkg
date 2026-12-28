"""Usage: synthcheck REAL.csv SYNTH1.csv [SYNTH2.csv ... SYNTH5.csv] [-o OUTPUT_DIR]   or   synthcheck --demo [-n N]"""
import argparse

import matplotlib

matplotlib.use("Agg")

from . import compare, demo  # noqa: E402
from .evaluate import MAX_SYNTHETIC  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(prog="synthcheck", description="Compare synthetic data with real data.")
    p.add_argument("real", nargs="?", help="Real data CSV.")
    p.add_argument("synthetic", nargs="*", help=f"1 to {MAX_SYNTHETIC} synthetic data CSVs.")
    p.add_argument("-o", "--output", help="Output folder (default: synthcheck_results).")
    p.add_argument("--demo", action="store_true", help="Run on random example data.")
    p.add_argument("-n", "--number", type=int, default=3,
                   help=f"With --demo: how many fake datasets to compare (1-{MAX_SYNTHETIC}, default 3).")
    p.add_argument("--missing", nargs="*", default=[""], help="Labels meaning missing.")
    p.add_argument("--alpha", type=float, default=0.1, help="Significance threshold of the LSM (default 0.1).")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for the LSM (default 4).")
    a = p.parse_args(argv)
    if a.demo:
        if not 1 <= a.number <= MAX_SYNTHETIC:
            p.error(f"-n/--number must be between 1 and {MAX_SYNTHETIC}")
        demo(a.number, a.output or "synthcheck_demo")
    elif a.real and a.synthetic:
        if len(a.synthetic) > MAX_SYNTHETIC:
            p.error(f"at most {MAX_SYNTHETIC} synthetic files (got {len(a.synthetic)})")
        compare(a.real, a.synthetic, a.output or "synthcheck_results", missing_tokens=a.missing,
                alpha=a.alpha, threads=a.threads)
    else:
        p.error("give a REAL CSV and 1 to 5 SYNTHETIC CSVs, or use --demo")
