"""Comparison table, radar plot and bar plot."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

BASELINE = "real_real_control"
BASELINE_LABEL = "Real reference"
BASELINE_COLOR = "#374151"
# Okabe-Ito colours; the first three match the original experiment's methods.
PALETTE = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
KNOWN = {
    "synthpop": ("Synthpop", "#0072B2"),
    "chow_liu_hybrid": ("Chow–Liu + CART", "#009E73"),
    "ctab_gan": ("CTAB-GAN", "#D55E00"),
}


@dataclass
class FidelityReport:
    """Result of :func:`synth_fidelity.compare`.

    ``raw`` holds the three raw metrics per method (rows) including the
    ``real_real_control`` baseline. Fidelity on each axis is
    ``1 - |raw - baseline|`` so the real baseline scores 1 everywhere, and the
    radar triangle's area summarises all three axes.
    """

    raw: pd.DataFrame
    details: pd.DataFrame
    settings: dict = field(default_factory=dict)
    compressor: str = "lzma"

    # ------------------------------------------------------------------ tables
    @property
    def axes(self) -> list[str]:
        return list(self.raw.columns)

    @property
    def fidelity(self) -> pd.DataFrame:
        """Per-axis fidelity in [0, 1]; the baseline row is all ones."""
        gap = self.raw.sub(self.raw.loc[BASELINE], axis="columns").abs()
        return (1 - gap).clip(lower=0.0)

    @property
    def area(self) -> pd.Series:
        a, b, c = self.fidelity.to_numpy().T
        return pd.Series(np.sqrt(3) / 4 * (a * b + b * c + c * a), index=self.raw.index, name="Triangle area")

    @property
    def area_pct(self) -> pd.Series:
        area = self.area
        return (100 * area / area[BASELINE]).rename("Area (% of real reference)")

    @property
    def table(self) -> pd.DataFrame:
        """Full comparison table: raw scores, fidelity, triangle area and % of baseline.

        Same layout as the experiment's ``fidelity_and_areas.csv``.
        """
        raw = self.raw.rename(columns=self._raw_names).add_suffix(" (raw)")
        fid = self.fidelity.rename(columns=self._raw_names).add_suffix(" fidelity")
        out = raw.join(fid)
        out["Triangle area"] = self.area
        out["Area (% of real reference)"] = self.area_pct
        return out

    @property
    def summary(self) -> pd.DataFrame:
        """Metric-by-method view with the real-real baseline as its own column."""
        out = self.raw.rename(columns=self._raw_names).T
        out.loc["Mean conditional TV"] = self.details["Mean conditional TV"]
        out.loc["Area (% of real reference)"] = self.area_pct
        cols = [c for c in out.columns if c != BASELINE] + [BASELINE]
        out = out[cols]
        out.index.name = "metric"
        return out

    def ranking(self) -> pd.DataFrame:
        """Methods ordered by area (% of baseline), best first."""
        t = self.table.drop(index=BASELINE)
        return t.sort_values("Area (% of real reference)", ascending=False)

    @property
    def _raw_names(self) -> dict:
        return {"NCD": f"{self.compressor.upper()} NCD"}

    # ------------------------------------------------------------------ plots
    def _styles(self):
        methods = list(self.raw.index)
        styles, k = [], 0
        for m in methods:
            if m == BASELINE:
                styles.append((m, BASELINE_LABEL, BASELINE_COLOR))
            elif m in KNOWN:
                styles.append((m, *KNOWN[m]))
            else:
                used = {KNOWN[x][1] for x in methods if x in KNOWN}
                free = [c for c in PALETTE if c not in used]
                styles.append((m, m, free[k % len(free)]))
                k += 1
        return styles

    def plot_radar(self, ax=None, title: str = "Fidelity vs. real reference"):
        """Radar plot of per-axis fidelity; returns the matplotlib Figure."""
        import matplotlib.pyplot as plt

        fidelity = self.fidelity
        n_axes = fidelity.shape[1]
        angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False)
        closed = np.r_[angles, 2 * np.pi]
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"}, layout="none")
            fig.subplots_adjust(left=0.15, right=0.85, top=0.85, bottom=0.20)
        else:
            fig = ax.figure
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetamin(0)
        ax.set_thetamax(360)
        ax.set_aspect("equal")
        for method, label, color in self._styles():
            v = fidelity.loc[method].to_numpy()
            v = np.r_[v, v[0]]
            ax.plot(closed, v, color=color, label=label,
                    linestyle=":" if method == BASELINE else "-", linewidth=2)
            ax.fill(closed, v, color=color, alpha=0.08)
        names = {"MAP alignment": "MAP fidelity", "NCD": "NCD fidelity",
                 "Conditional agreement": "Conditional fidelity"}
        ax.set_xticks(angles, [names.get(c, c) for c in fidelity.columns])
        ax.set_ylim(0, 1.04)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(axis="x", pad=15)
        ax.set_title(title, pad=30)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False)
        return fig

    def plot_bars(self, ax=None):
        """Horizontal bars of triangle area as % of the real reference; returns the Figure."""
        import matplotlib.pyplot as plt

        styles = self._styles()
        pct = self.area_pct.loc[[m for m, _, _ in styles]].to_numpy()
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 1.2 + 0.7 * len(styles)), layout="none")
            fig.subplots_adjust(left=0.27, right=0.95, top=0.95, bottom=0.17)
        else:
            fig = ax.figure
        bars = ax.barh([s[1] for s in styles], pct, color=[s[2] for s in styles])
        ax.invert_yaxis()
        ax.axvline(100, color=BASELINE_COLOR, linestyle=":", linewidth=1.5, zorder=0)
        ax.set_xlim(0, max(117, float(np.nanmax(pct)) * 1.12))
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Triangle area (% of real reference)")
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in pct], padding=4)
        ax.spines[["right", "top"]].set_visible(False)
        return fig

    # ------------------------------------------------------------------ output
    def save(self, output_dir, formats=("png", "pdf"), dpi: int = 300) -> Path:
        """Write table CSVs, settings JSON, radar and bar plots to ``output_dir``."""
        import matplotlib.pyplot as plt

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(out / "fidelity_and_areas.csv", index_label="method")
        self.summary.to_csv(out / "baseline_comparison.csv")
        self.details.to_csv(out / "details.csv", index_label="method")
        (out / "settings.json").write_text(json.dumps(self.settings, indent=2) + "\n")
        for name, fig in [("fidelity_radar", self.plot_radar()), ("triangle_areas", self.plot_bars())]:
            for ext in formats:
                fig.savefig(out / f"{name}.{ext}", dpi=dpi)
            plt.close(fig)
        return out

    def __repr__(self) -> str:
        with pd.option_context("display.width", 160, "display.max_columns", 20):
            return f"FidelityReport\n{self.summary.round(4)}"

    def _repr_html_(self) -> Optional[str]:
        return self.table.round(4).to_html()
