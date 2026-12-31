"""Jede Zahl des README (Abschnitt "Befunde") wird hier über dieselben Funktionen wie in der App nachgerechnet.

Die Messreihen sind deterministisch (SplitMix64-Populationen und -Ziehungen); die Bänder sind Rundungs- und Plattformreserve."""

import numpy as np
import pytest

import cup_constants as C
import cup_evaluation as E

REPS = 3000


def pct(x):
    return 100 * x


@pytest.fixture(scope="module")
def sites():
    return E.load_sites()


def test_persistent_site_spread_of_the_populations(sites):
    expected = {"gleich": 1.8, "verschieden": 3.1, "sehr_verschieden": 4.6}
    for pop, value in expected.items():
        assert pct(float(sites[pop]["post_a"].mean(axis=1).std())) == pytest.approx(value, abs=0.1)


def test_effects_in_the_populations(sites):
    assert pct(E.true_effect(sites, "verschieden", 1.2)) == pytest.approx(1.97, abs=0.03)
    assert pct(E.true_effect(sites, "sehr_verschieden", 1.4)) == pytest.approx(3.32, abs=0.05)


def test_variance_ratio_by_population_and_length_of_the_pre_period(sites):
    equal = E.summarize(sites, "gleich", 1.2, 50, 4, "vorab", reps=REPS)
    assert equal["var_ratio"] == pytest.approx(0.99, abs=0.04)
    for l, expected in ((1, 0.95), (6, 0.91)):
        s = E.summarize(sites, "verschieden", 1.2, 50, l, "vorab", reps=REPS)
        assert s["var_ratio"] == pytest.approx(expected, abs=0.04), l
    for l, expected in ((1, 0.85), (4, 0.745), (6, 0.745)):
        s = E.summarize(sites, "sehr_verschieden", 1.2, 50, l, "vorab", reps=REPS)
        assert s["var_ratio"] == pytest.approx(expected, abs=0.04), l
    s4 = E.summarize(sites, "sehr_verschieden", 1.2, 50, 4, "vorab", reps=REPS)
    assert s4["rho"] == pytest.approx(0.47, abs=0.03)
    assert 1 - s4["rho_sq"] == pytest.approx(0.77, abs=0.03)


def test_power_roh_gegen_cuped(sites):
    s = E.summarize(sites, "sehr_verschieden", 1.2, 50, 4, "vorab", reps=REPS)
    assert pct(s["raw"]["reject"]) == pytest.approx(28.0, abs=2.0)
    assert pct(s["cuped"]["reject"]) == pytest.approx(33.9, abs=2.0)
    s6 = E.summarize(sites, "sehr_verschieden", 1.2, 50, 6, "vorab", reps=REPS)
    assert pct(s6["cuped"]["reject"]) == pytest.approx(35.7, abs=2.0)
    mild = E.summarize(sites, "verschieden", 1.2, 50, 4, "vorab", reps=REPS)
    assert pct(mild["cuped"]["reject"]) - pct(mild["raw"]["reject"]) == pytest.approx(0.7, abs=2.0)
    assert abs(pct(s["cuped"]["bias"])) < 0.1


def test_sites_needed(sites):
    s = E.summarize(sites, "sehr_verschieden", 1.2, 50, 4, "vorab", reps=REPS)
    assert E.sites_needed(s["sd_y"], s["truth"]) == pytest.approx(207, abs=8)
    assert E.sites_needed(s["sd_y"] * np.sqrt(s["var_ratio"]), s["truth"]) == pytest.approx(155, abs=8)
    m = E.summarize(sites, "verschieden", 1.2, 50, 4, "vorab", reps=REPS)
    assert E.sites_needed(m["sd_y"], m["truth"]) == pytest.approx(131, abs=6)
    assert E.sites_needed(m["sd_y"] * np.sqrt(m["var_ratio"]), m["truth"]) == pytest.approx(121, abs=6)


def test_the_trap_covariate_after_assignment(sites):
    bad = E.summarize(sites, "sehr_verschieden", 1.4, 50, 4, "gleichzeitig", reps=REPS)
    good = E.summarize(sites, "sehr_verschieden", 1.4, 50, 4, "vorab", reps=REPS)
    assert pct(bad["truth"]) == pytest.approx(3.32, abs=0.05)
    assert pct(bad["cuped"]["mean"]) == pytest.approx(1.96, abs=0.12)
    assert 1 - bad["cuped"]["mean"] / bad["truth"] == pytest.approx(0.41, abs=0.04)
    assert pct(bad["raw"]["reject"]) == pytest.approx(74.4, abs=2.5)
    assert pct(bad["cuped"]["reject"]) == pytest.approx(38.8, abs=2.5)
    assert pct(good["cuped"]["reject"]) == pytest.approx(84.3, abs=2.5)
    assert pct(good["cuped"]["mean"]) == pytest.approx(3.28, abs=0.08)


def test_false_alarm_rate_and_coverage_without_effect_on_many_experiments(sites):
    big = E.summarize(sites, "sehr_verschieden", 1.0, 50, 4, "vorab", reps=100_000)
    for name in ("raw", "cuped"):
        assert pct(big[name]["reject"]) == pytest.approx(4.9, abs=0.25), name
        assert pct(big[name]["coverage"]) == pytest.approx(95.1, abs=0.25), name


def test_estimate_is_pulled_towards_zero_at_small_n(sites):
    for pop in ("gleich", "sehr_verschieden"):
        small = E.summarize(sites, pop, 1.8, 10, 4, "vorab", reps=100_000)
        assert -0.35 < pct(small["cuped"]["bias"]) < -0.2, pop            # README: bei 10 bis etwa 0,3 Punkte zur Null hin
        many = E.summarize(sites, pop, 1.8, 50, 4, "vorab", reps=100_000)
        assert abs(pct(many["cuped"]["bias"])) < 0.1, pop                  # README: bei 50 unter 0,1 Punkte


def test_false_alarm_rate_of_the_trap(sites):
    trap = E.summarize(sites, "sehr_verschieden", 1.0, 50, 4, "gleichzeitig", reps=4000)
    assert pct(trap["cuped"]["reject"]) == pytest.approx(5.0, abs=1.2)


def test_default_seed_tips_the_result_over_the_threshold(sites):
    one = E.run_one(sites, {"pop": "verschieden", "z": 1.2, "n": 50, "l": 4, "mode": "vorab", "seed": 16})
    assert one["raw"]["p"] == pytest.approx(0.053, abs=0.002)
    assert one["cuped"]["p"] == pytest.approx(0.046, abs=0.002)


def test_verschieden_power_difference_is_small(sites):
    s = E.summarize(sites, "verschieden", 1.2, 50, 4, "vorab", reps=REPS)
    assert pct(s["raw"]["reject"]) == pytest.approx(42.1, abs=2.0)
    assert pct(s["cuped"]["reject"]) == pytest.approx(42.8, abs=2.0)


def test_values_shown_by_the_app_for_very_different_sites(sites):
    """README: die App (1 000 Experimente) zeigt bei vier Fenstern Varianzverhältnis 0,77 und 159 statt 207 Standorte."""
    s = E.summarize(sites, "sehr_verschieden", 1.2, 50, 4, "vorab", reps=C.LIVE_REPS)
    assert s["var_ratio"] == pytest.approx(0.77, abs=0.005)
    assert E.sites_needed(s["sd_y"], s["truth"]) == pytest.approx(207, abs=1)
    assert E.sites_needed(s["sd_y"] * np.sqrt(s["var_ratio"]), s["truth"]) == pytest.approx(159, abs=1)


def test_gain_of_the_pre_period_on_many_experiments(sites):
    """README: bei 100 000 Experimenten 0,86, 0,76 und 0,73 (ein, vier, sechs Fenster) und 158 statt 208 Standorte."""
    runs = {l: E.summarize(sites, "sehr_verschieden", 1.2, 50, l, "vorab", reps=100_000) for l in (1, 4, 6)}
    for l, expected in ((1, 0.86), (4, 0.76), (6, 0.73)):
        assert runs[l]["var_ratio"] == pytest.approx(expected, abs=0.006), l
    s = runs[4]
    assert E.sites_needed(s["sd_y"], s["truth"]) == pytest.approx(208, abs=1)
    assert E.sites_needed(s["sd_y"] * np.sqrt(s["var_ratio"]), s["truth"]) == pytest.approx(158, abs=1)
