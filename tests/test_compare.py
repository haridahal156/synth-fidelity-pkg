import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from synth_fidelity import BASELINE, compare


def make_real(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 3, n)
    b = (a + rng.integers(0, 2, n)) % 4          # depends on a
    c = np.where(rng.random(n) < 0.8, b, rng.integers(0, 4, n))
    d = rng.integers(0, 5, n)
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d}).astype(str)


def shuffled(real, seed=1):
    """Independent column shuffles: right marginals, no dependence."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: rng.permutation(real[c].to_numpy()) for c in real})


FAST = dict(ncd_iterations=3, depth=4)


def test_single_synthetic_dataframe():
    real = make_real()
    report = compare(real, make_real(seed=5), **FAST)
    assert list(report.raw.index) == ["synthetic", BASELINE]
    assert np.allclose(report.fidelity.loc[BASELINE], 1.0)
    assert report.area_pct[BASELINE] == pytest.approx(100.0)
    assert ((report.fidelity >= 0) & (report.fidelity <= 1)).all().all()


def test_good_generator_beats_shuffled():
    real = make_real(800)
    report = compare(real, {"good": make_real(800, seed=7), "shuffled": shuffled(real)}, **FAST)
    pct = report.area_pct
    assert pct["good"] > pct["shuffled"]
    assert report.ranking().index[0] == "good"


def test_table_layout_and_save(tmp_path):
    real = make_real()
    report = compare(real, {"x": make_real(seed=3)}, **FAST)
    t = report.table
    assert "Area (% of real reference)" in t.columns
    assert "LZMA NCD fidelity" in t.columns
    assert BASELINE in report.summary.columns
    out = report.save(tmp_path, formats=("png",), dpi=50)
    for name in ["fidelity_and_areas.csv", "baseline_comparison.csv", "details.csv",
                 "settings.json", "fidelity_radar.png", "triangle_areas.png"]:
        assert (out / name).exists()


def test_csv_paths_and_holdout(tmp_path):
    real = make_real(600)
    real.iloc[:300].to_csv(tmp_path / "train.csv", index=False)
    real.iloc[300:].to_csv(tmp_path / "test.csv", index=False)
    make_real(300, seed=9).to_csv(tmp_path / "syn.csv", index=False)
    report = compare(tmp_path / "train.csv", tmp_path / "syn.csv",
                     real_holdout=tmp_path / "test.csv", **FAST)
    assert report.settings["split"] == "provided holdout"
    assert report.settings["real_reference_rows"] == 300


def test_missing_columns_warn_and_are_skipped():
    real = make_real()
    syn = make_real(seed=4).drop(columns=["d"])
    with pytest.warns(UserWarning, match="lacks 1 real column"):
        report = compare(real, syn, **FAST)
    assert report.settings["columns"] == 3


def test_cli(tmp_path):
    from synth_fidelity.cli import main

    make_real().to_csv(tmp_path / "real.csv", index=False)
    make_real(seed=2).to_csv(tmp_path / "s.csv", index=False)
    main([str(tmp_path / "real.csv"), f"mine={tmp_path / 's.csv'}", "-o", str(tmp_path / "out"),
          "--ncd-iterations", "2", "-q"])
    assert (tmp_path / "out" / "fidelity_radar.png").exists()
