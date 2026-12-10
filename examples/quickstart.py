"""Toy example: a dependence-preserving generator vs. one that shuffles columns."""
import numpy as np
import pandas as pd

from synth_fidelity import compare


def survey(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.choice(["18-34", "35-54", "55+"], n)
    vaccinated = np.where((age == "55+") | (rng.random(n) < 0.4), "yes", "no")
    symptoms = np.where(vaccinated == "yes", rng.choice(["none", "mild"], n), rng.choice(["mild", "severe"], n))
    region = rng.choice(["north", "south", "east", "west"], n)
    return pd.DataFrame({"age": age, "vaccinated": vaccinated, "symptoms": symptoms, "region": region})


real = survey(2000, seed=0)
good = survey(1000, seed=1)
rng = np.random.default_rng(2)
shuffled = pd.DataFrame({c: rng.permutation(real[c].to_numpy())[:1000] for c in real})

report = compare(real, {"good_generator": good, "shuffled_columns": shuffled})
print(report.table.round(3))
report.save("example_results")
