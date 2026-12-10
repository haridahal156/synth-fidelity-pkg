# synth-fidelity

Compare one synthetic categorical dataset with the real data against a real-vs-real baseline. It produces a **radar plot** (synthetic vs. baseline triangle), a **bar plot** and a **comparison table**.

```bash
pip install git+https://github.com/haridahal156/synth-fidelity-pkg.git
```

```python
from synth_fidelity import compare

report = compare("real.csv", "synthetic.csv")   # DataFrames work too
report.table              # raw, fidelity, triangle area, % of real reference
report.save("results")    # fidelity_and_areas.csv, fidelity_radar.png/pdf, triangle_areas.png/pdf
```

```bash
synth-fidelity real.csv synthetic.csv -o results
```

The real data is split 50/50 at random: one half fits the evaluators, and the other half is the reference for the real baseline. The optional `missing_tokens=` / `--missing` lists labels that mean missing.

## Metrics

| Axis | Synthetic score | Real baseline |
| --- | --- | --- |
| MAP alignment | Mean P(observed) / P(mode) under CART models (depth 8) fitted on real data | The same score on held-out real rows |
| LZMA NCD | Compression distance, 128 real vs. 128 synthetic rows, averaged over 20 resamples | Two disjoint real samples |
| Conditional agreement | 1 − TV between the conditionals of a real-fitted and a synthetic-fitted model | Two models fitted on disjoint real halves |

Fidelity on each axis is `1 − |score − baseline|`. The triangle area `√3/4·(ab+bc+ca)` is reported as a % of the baseline's area.
