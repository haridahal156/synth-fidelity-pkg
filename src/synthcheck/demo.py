"""Random example data to check that the package works."""
import numpy as np
import pandas as pd

from .evaluate import MAX_SYNTHETIC, compare


def example_data(n=1000, seed=0, fakes=1):
    """Return random survey-like data: ``(real, fake)``, or ``(real, [fake1, ...])`` if ``fakes > 1``.

    The real data has dependent columns. Each fake dataset keeps every column's
    distribution but only partly keeps the links between columns; with several
    fakes, each one keeps fewer links than the one before (fake 1 is the best).
    """
    rng = np.random.default_rng(seed)

    def survey(n, link):
        age = rng.choice(["18-34", "35-54", "55+"], n, p=[0.3, 0.4, 0.3])
        smoker = np.where(rng.random(n) < link, np.where(age == "18-34", "yes", "no"), rng.choice(["yes", "no"], n))
        cough = np.where(rng.random(n) < link, np.where(smoker == "yes", "often", "rarely"),
                         rng.choice(["often", "rarely", "never"], n))
        region = rng.choice(["north", "south", "east", "west"], n)
        vaccinated = np.where(rng.random(n) < link, np.where(age == "55+", "yes", "no"), rng.choice(["yes", "no"], n))
        return pd.DataFrame({"age": age, "smoker": smoker, "cough": cough, "region": region, "vaccinated": vaccinated})

    real = survey(n, link=0.8)
    if fakes == 1:
        return real, survey(n, link=0.4)
    return real, [survey(n, link=lk) for lk in np.linspace(0.7, 0.2, fakes)]


def demo(n=3, output="synthcheck_demo"):
    """Run the full comparison on random example data with ``n`` (1-5) fake datasets.

    Fake 1 keeps the most links between columns and fake ``n`` the fewest.
    """
    if not 1 <= n <= MAX_SYNTHETIC:
        raise ValueError(f"n must be between 1 and {MAX_SYNTHETIC} (got {n}).")
    real, fake = example_data(fakes=n)
    if n > 1:
        fake = {f"fake {i + 1}": f for i, f in enumerate(fake)}
    return compare(real, fake, output)
