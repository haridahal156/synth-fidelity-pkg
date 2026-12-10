"""Random example data to check that the package works."""
import numpy as np
import pandas as pd

from .evaluate import compare


def example_data(n=1000, seed=0):
    """Return a random survey-like ``(real, fake)`` pair of DataFrames.

    The real data has dependent columns. The fake data keeps each column's
    distribution but only partly keeps the links between columns.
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

    return survey(n, link=0.8), survey(n, link=0.4)


def demo(output="synthcheck_demo"):
    """Run the full comparison on random example data."""
    real, fake = example_data()
    return compare(real, fake, output)
