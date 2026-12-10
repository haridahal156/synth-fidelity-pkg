# synth-fidelity

Compare **synthetic** categorical data with the **real** data it imitates. You get three outputs:

- **Radar plot**: fidelity on three axes, with the real-vs-real baseline drawn as the dotted reference triangle.
- **Bar plot**: triangle area of each method as a percentage of the real baseline.
- **Comparison table**: raw scores, per-axis fidelity, triangle area and % of baseline for every method, alongside the real baseline.

The metrics come from the held-out survey-synthesis fidelity experiment (Synthpop vs. Chow–Liu + CART vs. CTAB-GAN). This package works on *any* synthetic data: pass the real table and one or more synthetic tables. It does not generate synthetic data.

## Install

```bash
pip install git+https://github.com/haridahal156/synth-fidelity-pkg.git
```

or from a clone: `pip install -e .`

## Python usage

```python
from synth_fidelity import compare

# One synthetic dataset (DataFrames or CSV paths)
report = compare("real.csv", "synthetic.csv")

# ...or several methods side by side
report = compare(
    "real.csv",
    {"synthpop": "synthpop.csv", "chow_liu_hybrid": "chow_liu.csv", "ctab_gan": "ctab.csv"},
    missing_tokens=["", "Missing data"],
    drop_columns=["respondent_id"],
)

report.table          # full comparison table (raw, fidelity, area, % of real reference)
report.summary        # metric x method, with the real_real_control baseline column
report.ranking()      # methods sorted best-first by area
report.plot_radar()   # matplotlib Figure
report.plot_bars()    # matplotlib Figure
report.save("fidelity_results")   # CSVs + PNG/PDF plots
```

If you have real rows the generator never saw, pass them so that the baseline uses truly held-out data:

```python
report = compare(train_df, synthetic_df, real_holdout=test_df)
```

Otherwise `real` is split 50/50 at random (seeded): one half fits the evaluators, and the other half is the reference.

## Command line

```bash
synth-fidelity real.csv synthpop.csv chow_liu_hybrid.csv ctab_gan.csv -o fidelity_results
synth-fidelity real.csv mine=out/my_synth.csv --holdout test.csv --missing "" "Missing data"
```

`fidelity_results/` contains:

| File | Contents |
| --- | --- |
| `fidelity_and_areas.csv` | Raw score, fidelity per axis, triangle area and area as % of the real reference, one row per method plus `real_real_control` |
| `baseline_comparison.csv` | Metric × method table with the real baseline as its own column |
| `details.csv` | Mean conditional TV, NCD spread, row counts and unseen-category rate |
| `settings.json` | Sample sizes and parameters used |
| `fidelity_radar.{png,pdf}` | Radar plot |
| `triangle_areas.{png,pdf}` | Bar plot |

## Metrics

All values are treated as categories. A real–real **baseline** is computed for each axis, so the noise floor of the real data is part of the comparison.

| Axis | Raw score | Real baseline |
| --- | --- | --- |
| **MAP alignment** | For each column, a CART model (depth 8) is fitted on the real training half to predict that column from all the others. A row's score is P(observed value) / P(most likely value), averaged over non-blank cells and then over rows. | The same score on the real reference rows |
| **NCD** (LZMA) | Normalised compression distance between 128 real reference rows and 128 synthetic rows, averaged over 20 resamples | NCD between two disjoint sets of 128 real reference rows |
| **Conditional agreement** | 1 − mean total-variation distance between the conditional distributions of a model fitted on real data and one fitted on synthetic data, both evaluated on the real reference contexts. Both fits use the same number of rows. | Two models fitted on disjoint real halves |

**Fidelity** on each axis is `1 − |raw − baseline|`, so the real baseline scores 1. The radar **triangle area** is `√3/4·(ab + bc + ca)`, reported as a % of the baseline's area (100%).

Columns with more than 20 levels keep their 19 most frequent training levels, and the rest are grouped as `__OTHER__`. Columns that are constant in the real training data are skipped. Real columns missing from a synthetic set are left out with a warning.

## Development

```bash
pip install -e ".[test]"
pytest
```

## License

MIT
