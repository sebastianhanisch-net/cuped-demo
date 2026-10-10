"""Erzeugt `precomputed_sites.json`: je Standort-Population viele Standorte mit einer persistenten Eigenheit (wahre Nachfrage-
Dispersion), dazu je Standort Vorperioden-Fenster unter Regel A und Nachperioden-Fenster unter Regel A und B.

    python generate_precomputed.py            # etwa eine halbe Minute, nutzt alle Kerne

Jedes Fenster ist ein eigener SplitMix64-Strom mit festem Seed (Population, Standort, Platz): das Ergebnis hängt weder von
der Zahl der Prozesse noch von der Plattform ab."""

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cup_constants as C
from cup_rng import SplitMix64
from cup_vehicle import window_service_level

OUT = Path(__file__).resolve().parent / "precomputed_sites.json"
Z_B = C.Z_GRID


def shape_of(pop, site):
    """Wahre Dispersion des Standorts: gleichverteilt aus der Liste der Population, festgelegt durch den Seed."""
    shapes = C.POPULATION_SHAPES[pop]
    return shapes[SplitMix64(31_337 + 977 * C.POPULATIONS.index(pop) + 13 * site).next() % len(shapes)]


def _seed(pop_index, site, slot):
    return 1_000_003 * (pop_index + 1) + 4_001 * site + 17 * slot + 1


def _site(args):
    pop, pop_index, site = args
    shape = shape_of(pop, site)
    pre = [window_service_level(C.Z_A, SplitMix64(_seed(pop_index, site, k)), shape=shape) for k in range(C.PRE_WINDOWS)]
    post_a = [window_service_level(C.Z_A, SplitMix64(_seed(pop_index, site, 100 + k)), shape=shape) for k in range(C.POST_WINDOWS)]
    post_b = {}
    for zi, z in enumerate(Z_B):
        post_b[f"{z:.1f}"] = [window_service_level(z, SplitMix64(_seed(pop_index, site, 200 + 50 * zi + k)), shape=shape)
                              for k in range(C.POST_WINDOWS)]
    r = lambda xs: [round(x, 5) for x in xs]  # noqa: E731
    return shape, r(pre), r(post_a), {k: r(v) for k, v in post_b.items()}


def main():
    t0 = time.time()
    data = {"meta": {"sites": C.SITES_PER_POPULATION, "pre_windows": C.PRE_WINDOWS, "post_windows": C.POST_WINDOWS,
                     "z_grid": list(Z_B), "disp_assumed": C.DISP}, "populations": {}}
    with mp.Pool() as pool:
        for pi, pop in enumerate(C.POPULATIONS):
            rows = pool.map(_site, [(pop, pi, s) for s in range(C.SITES_PER_POPULATION)], chunksize=50)
            data["populations"][pop] = {
                "shape": [r[0] for r in rows], "pre": [r[1] for r in rows], "post_a": [r[2] for r in rows],
                "post_b": {f"{z:.1f}": [r[3][f"{z:.1f}"] for r in rows] for z in Z_B},
            }
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT.name}: {len(C.POPULATIONS)} Populationen à {C.SITES_PER_POPULATION} Standorte, {time.time() - t0:.0f} s, "
          f"{OUT.stat().st_size / 1024:.0f} KB", file=sys.stderr)


if __name__ == "__main__":
    main()
