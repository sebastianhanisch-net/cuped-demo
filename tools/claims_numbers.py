"""Gibt die Zahlen aus, die das README nennt (dieselben Funktionen wie die App); Grundlage für tests/test_claims.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import cup_evaluation as E  # noqa: E402

sites = E.load_sites()
for pop in ("verschieden", "sehr_verschieden"):
    s = E.summarize(sites, pop, 1.2, 50, 4, "vorab", reps=3000)
    eff = s["truth"]
    n_raw = E.sites_needed(s["sd_y"], eff)
    n_cu = E.sites_needed(s["sd_y"] * np.sqrt(s["var_ratio"]), eff)
    print(pop, "Wirkung", round(100 * eff, 2), "sd_y", round(100 * s["sd_y"], 2), "Varianzverh.", round(s["var_ratio"], 3),
          "n roh", n_raw, "n CUPED", n_cu)
