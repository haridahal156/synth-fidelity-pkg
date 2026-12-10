"""Comparison table, radar plot and bar plot."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASELINE, SYNTHETIC = "real_real_control", "synthetic"
GREY = "#374151"
LOG_CAP = 3  # -log10(1 - fidelity) is capped at 3, i.e. fidelity >= 0.999 plots as perfect
STYLES = [(SYNTHETIC, "Synthetic data", "#0072B2"), (BASELINE, "Real reference", GREY)]


class FidelityReport:
    """Raw metrics for the synthetic data and the real baseline; fidelity on each axis is ``1 - |raw - baseline|``."""

    def __init__(self, raw: pd.DataFrame):
        self.raw = raw
        self.fidelity = (1 - raw.sub(raw.loc[BASELINE], axis="columns").abs()).clip(lower=0)
        a, b, c = self.fidelity.to_numpy().T
        self.area = pd.Series(np.sqrt(3) / 4 * (a * b + b * c + c * a), index=raw.index)
        self.area_pct = 100 * self.area / self.area[BASELINE]

    @property
    def table(self) -> pd.DataFrame:
        """Raw scores, fidelity, triangle area and % of the real baseline."""
        out = self.raw.add_suffix(" (raw)").join(self.fidelity.add_suffix(" fidelity"))
        out["Triangle area"] = self.area
        out["Area (% of real reference)"] = self.area_pct
        return out

    def plot_radar(self):
        angles = np.linspace(0, 2 * np.pi, 3, endpoint=False)
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})
        fig.subplots_adjust(left=0.15, right=0.85, top=0.85, bottom=0.20)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        # -log10(1 - fidelity): spreads out values close to 1 (0.9 -> 1, 0.99 -> 2, 0.999 -> 3).
        log_fid = -np.log10(np.clip(1 - self.fidelity, 10.0 ** -LOG_CAP, 1))
        for m, label, color in STYLES:
            v = np.r_[log_fid.loc[m].to_numpy(), log_fid.loc[m].iloc[0]]
            ax.plot(np.r_[angles, 2 * np.pi], v, color=color, label=label, linewidth=2,
                    linestyle=":" if m == BASELINE else "-")
            ax.fill(np.r_[angles, 2 * np.pi], v, color=color, alpha=0.08)
        ax.set_xticks(angles, ["MAP fidelity", "NCD fidelity", "Conditional fidelity"])
        ax.set_ylim(0, LOG_CAP * 1.04)
        ticks = np.arange(1, LOG_CAP + 1)
        ax.set_yticks(ticks, [f"{t} ({1 - 10.0 ** -t:g})" for t in ticks])
        ax.tick_params(axis="x", pad=15)
        ax.set_title("Fidelity vs. real reference: −log₁₀(1 − fidelity)", pad=30)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=2, frameon=False)
        return fig

    def plot_bars(self):
        pct = self.area_pct.loc[[m for m, _, _ in STYLES]].to_numpy()
        fig, ax = plt.subplots(figsize=(8, 2.8))
        fig.subplots_adjust(left=0.27, right=0.95, top=0.95, bottom=0.25)
        bars = ax.barh([s[1] for s in STYLES], pct, color=[s[2] for s in STYLES])
        ax.invert_yaxis()
        ax.set_xlim(0, max(117, pct.max() * 1.12))
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Triangle area (% of real reference)")
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in pct], padding=4)
        ax.spines[["right", "top"]].set_visible(False)
        return fig

    def show(self):
        """Print the table; in Jupyter also display both plots."""
        print(self.table.round(4).to_string())
        try:
            from IPython import get_ipython
            from IPython.display import display
        except ImportError:
            return
        if get_ipython() is not None:
            for fig in (self.plot_radar(), self.plot_bars()):
                display(fig)
                plt.close(fig)

    def __repr__(self):
        return f"Synthetic data area: {self.area_pct[SYNTHETIC]:.1f}% of the real reference (100%)"

    def save(self, output_dir):
        """Write the table (CSV) and both plots (PNG, PDF) to ``output_dir``."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(out / "fidelity_and_areas.csv")
        for name, fig in [("fidelity_radar", self.plot_radar()), ("triangle_areas", self.plot_bars())]:
            for ext in ("png", "pdf"):
                fig.savefig(out / f"{name}.{ext}", dpi=300)
            plt.close(fig)
        return out
