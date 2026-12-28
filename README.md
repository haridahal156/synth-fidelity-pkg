# synthcheck

Compare one synthetic categorical dataset with the real data against a real-vs-real baseline. It produces a **radar plot** (synthetic vs. baseline triangle), a **bar plot** and a **comparison table**.

The conditional distributions behind the metrics come from the Large Science Model in [lsmkit](https://github.com/zeroknowledgediscovery/lsmkit).

## Install

Requires Linux x86-64 (glibc 2.35 or newer) and Python 3.10 or later. No C++ compiler is needed. From this folder:

```bash
pip install .
```

`notebooks/synthcheck_lsmkit.ipynb` is a worked example.

## Use

To check that it works, run the built-in demo. It compares a random "real" dataset with three random "fake" ones of decreasing quality and saves the results to `synthcheck_demo/`:

```bash
synthcheck --demo
```

Choose how many fake datasets to compare (1 to 5, default 3) with `-n` / `--number`:

```bash
synthcheck --demo -n 5
```

In Python, `from synthcheck import demo; demo()` does the same, and `demo(n=5)` picks the number. `example_data()` returns the two random DataFrames if you want to try them yourself.

On your own data, from a terminal:

```bash
synthcheck real.csv synthetic.csv
```

In Python or Jupyter:

```python
from synthcheck import compare

compare("real.csv", "synthetic.csv")
```

To compare several synthetic datasets (up to 5) in one go, list them all after the real file. No count is needed:

```bash
synthcheck real.csv synth1.csv synth2.csv synth3.csv
```

```python
compare("real.csv", ["synth1.csv", "synth2.csv", "synth3.csv"])
compare(real_df, {"method A": df_a, "method B": df_b})   # choose your own names
```

Each synthetic dataset is labelled with its file name (or your dict key) and gets its own triangle, bar and table row next to the real reference.

Either way, it prints the comparison table, shows the radar and bar plots (in Jupyter), and saves everything to `synthcheck_results/`: `fidelity_and_areas.csv`, `fidelity_radar.png/pdf` and `triangle_areas.png/pdf`. Pandas DataFrames work in place of CSV paths. To choose the folder, use `compare(real, synthetic, "my_folder")` or `synthcheck real.csv synthetic.csv -o my_folder`. The returned report also gives `report.table`, `report.plot_radar()` and `report.plot_bars()`.

The real data is split 50/50 at random: one half fits the evaluators, and the other half is the reference for the real baseline. The optional `missing_tokens=` / `--missing` lists labels that mean missing. Missing cells are treated as unknown evidence by the model, not as a category of their own.

`compare(..., alpha=0.1, threads=4)` sets the model's significance threshold for splits and the number of CPU threads. One model covers all columns, and training is deterministic; `seed` only controls the data splits and resampling.

## Metrics

| Axis | Synthetic score | Real baseline |
| --- | --- | --- |
| MAP alignment | Mean P(observed) / P(mode) under a Large Science Model fitted on real training rows | The same score on held-out real rows |
| LZMA NCD | Compression distance, 128 real vs. 128 synthetic rows, averaged over 20 resamples | Two disjoint real samples |
| Conditional agreement | 1 − TV between the conditionals of a real-fitted and a synthetic-fitted model | Two models fitted on disjoint real halves |

Fidelity on each axis is `1 − |score − baseline|`. The radar plot shows `−log₁₀(1 − fidelity)` so values near 1 are easier to tell apart. The rings are 0.9, 0.99 and 0.999, and values of 0.999 or more plot as 3, where the real reference sits. The table and bar plot use plain fidelity. The triangle area `√3/4·(ab+bc+ca)` is reported as a % of the baseline's area.

## License

This package is MIT licensed. Its dependency lsmkit has its own [non-commercial license](https://github.com/zeroknowledgediscovery/lsmkit/blob/main/LICENSE) from the University of Kentucky.
