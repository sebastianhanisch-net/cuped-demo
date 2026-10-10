"""CUPED: Handrechnung an einer Mini-Instanz, Gegenprobe gegen die Regression, Eigenschaften der Populationen."""

import numpy as np
import pytest

import cup_constants as C
import cup_evaluation as E


def test_cuped_by_hand_on_a_mini_instance():
    # A: x = [0, 2], y = [1, 5]; B: x = [1, 3], y = [4, 8]. Gepoolt x = [0, 2, 1, 3] (Mittel 1,5), y = [1, 5, 4, 8].
    # Cov-Summe = 11, Var-Summe = 5, theta = 2,2. Angepasst A: 1 - 2,2 (0 - 1,5) = 4,3 und 5 - 2,2 (2 - 1,5) = 3,9; B: 5,1 und 4,7.
    res = E.analyze(np.array([[1.0, 5.0]]), np.array([[4.0, 8.0]]), np.array([[0.0, 2.0]]), np.array([[1.0, 3.0]]))
    assert float(res["theta"][0]) == pytest.approx(2.2)
    assert float(res["raw"]["diff"][0]) == pytest.approx(3.0)
    assert float(res["cuped"]["diff"][0]) == pytest.approx(0.8)


def test_a_covariate_without_relation_changes_nothing_in_expectation():
    rng = np.random.default_rng(1)
    y_a, y_b = rng.normal(0.9, 0.05, (4000, 40)), rng.normal(0.93, 0.05, (4000, 40))
    x_a, x_b = rng.normal(0, 1, (4000, 40)), rng.normal(0, 1, (4000, 40))
    res = E.analyze(y_a, y_b, x_a, x_b)
    assert res["cuped"]["diff"].mean() == pytest.approx(res["raw"]["diff"].mean(), abs=0.0008)
    ratio = res["cuped"]["diff"].var() / res["raw"]["diff"].var()
    assert ratio == pytest.approx(1.0, abs=0.06)


def test_the_variance_ratio_follows_one_minus_rho_squared_on_correlated_data():
    rng = np.random.default_rng(2)
    reps, n, rho = 6000, 40, 0.7
    x = rng.normal(0, 1, (reps, 2 * n))
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(0, 1, (reps, 2 * n)) + np.where(np.arange(2 * n) >= n, 0.3, 0.0)
    res = E.analyze(y[:, :n], y[:, n:], x[:, :n], x[:, n:])
    ratio = res["cuped"]["diff"].var() / res["raw"]["diff"].var()
    assert ratio == pytest.approx(1 - rho**2, abs=0.04)
    assert res["cuped"]["diff"].mean() == pytest.approx(0.3, abs=0.01)


def test_cuped_equals_the_ancova_regression_when_theta_is_taken_within_the_arms():
    """Gegenprobe: die Regression y ~ 1 + Arm + x liefert dieselbe Differenz wie CUPED mit theta aus den Armen."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 25
        x = rng.normal(0, 1, 2 * n)
        arm = np.r_[np.zeros(n), np.ones(n)]
        y = 0.8 * x + 0.5 * arm + rng.normal(0, 0.5, 2 * n)
        design = np.column_stack([np.ones(2 * n), arm, x])
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        xa, xb, ya, yb = x[:n], x[n:], y[:n], y[n:]
        xw = np.concatenate([xa - xa.mean(), xb - xb.mean()])
        yw = np.concatenate([ya - ya.mean(), yb - yb.mean()])
        theta = (xw * yw).sum() / (xw * xw).sum()
        cuped = (yb - theta * xb).mean() - (ya - theta * xa).mean()
        assert cuped == pytest.approx(coef[1], abs=1e-10)


def test_population_effects_are_positive_and_grow_with_the_safety_factor():
    sites = E.load_sites()
    for pop in C.POPULATIONS:
        effects = [E.true_effect(sites, pop, z) for z in C.Z_GRID]
        assert all(b > a for a, b in zip(effects, effects[1:]))
        assert effects[0] > 0.01
        assert E.true_effect(sites, pop, 1.0) == 0.0


def test_populations_differ_in_the_persistent_site_spread():
    sites = E.load_sites()
    spread = {pop: float(sites[pop]["post_a"].mean(axis=1).std()) for pop in C.POPULATIONS}
    assert spread["gleich"] < spread["verschieden"] < spread["sehr_verschieden"]
    assert set(np.unique(sites["gleich"]["shape"])) == {5}


def test_vorab_covariate_is_valid_and_gives_a_gain_only_with_different_sites():
    sites = E.load_sites()
    same = E.summarize(sites, "gleich", 1.2, 50, 4, "vorab", reps=1500)
    diff = E.summarize(sites, "sehr_verschieden", 1.2, 50, 4, "vorab", reps=1500)
    assert same["var_ratio"] == pytest.approx(1.0, abs=0.06)
    assert diff["var_ratio"] < 0.85
    assert abs(diff["cuped"]["bias"]) < 0.0007
    assert diff["cuped"]["reject"] > diff["raw"]["reject"] + 0.02


def test_covariate_measured_after_assignment_loses_part_of_the_effect():
    sites = E.load_sites()
    ok = E.summarize(sites, "sehr_verschieden", 1.4, 50, 4, "vorab", reps=1500)
    bad = E.summarize(sites, "sehr_verschieden", 1.4, 50, 4, "gleichzeitig", reps=1500)
    assert bad["cuped"]["mean"] < 0.7 * bad["truth"]
    assert bad["raw"]["mean"] == pytest.approx(bad["truth"], abs=0.003)
    assert ok["cuped"]["mean"] == pytest.approx(ok["truth"], abs=0.003)
    aa = E.summarize(sites, "sehr_verschieden", 1.0, 50, 4, "gleichzeitig", reps=2500)
    assert aa["cuped"]["reject"] < 0.08          # der Fehler ist im A/A-Test nicht zu sehen


def test_longer_pre_period_never_hurts_much(tmp_path=None):
    sites = E.load_sites()
    v = [E.summarize(sites, "sehr_verschieden", 1.2, 50, l, "vorab", reps=1200)["var_ratio"] for l in (1, 2, 4, 6)]
    assert v[0] > v[-1] + 0.05
    assert v[-1] < 0.82


def test_run_one_is_deterministic():
    sites = E.load_sites()
    s = {"pop": "verschieden", "z": 1.2, "n": 30, "l": 4, "mode": "vorab", "seed": 3}
    a, b = E.run_one(sites, s), E.run_one(sites, s)
    assert np.array_equal(a["y_a"], b["y_a"]) and a["theta"] == b["theta"]
    assert len(a["y_a"]) == len(a["x_a"]) == 30


def test_demand_dispersion_of_the_site_changes_its_service_level_persistently():
    """Zweig-Test der Standort-Eigenheit: gleiche Regel, volatilere Nachfrage (kleine Dispersion) gibt weniger Servicegrad."""
    from cup_vehicle import run_units, window_service_level
    from cup_rng import SplitMix64

    def mean_level(shape):
        rng = SplitMix64(500 + shape)
        return float(np.mean([window_service_level(1.0, rng, shape=shape) for _ in range(120)]))

    assert mean_level(2) < mean_level(5) < mean_level(12)
    assert len(run_units(1.0, 3, 1)) == 3
