"""Orakel-Tests: der Kern gegen einen unabhängigen Rechenweg (ORACLE-PLAYBOOK §2).

1. CUPED-Differenz (theta aus den Armen) gegen die Kleinste-Quadrate-Regression y ~ 1 + Arm + x.
2. Varianzverhältnis gegen die Formel 1 - rho^2 auf korrelierten Normaldaten.
3. Welch-Test auf den angepassten Werten gegen scipy.
4. Fehlalarmrate und Abdeckung auf Normaldaten (CUPED ist ein gültiger Test)."""

import numpy as np
import pytest
from scipy import stats

import cup_evaluation as E
import cup_stats as S


def test_cuped_difference_equals_ols_arm_coefficient():
    rng = np.random.default_rng(11)
    for _ in range(30):
        n = 30
        x = rng.normal(0, 1, 2 * n)
        arm = np.r_[np.zeros(n), np.ones(n)]
        y = 1.1 * x - 0.4 * arm + rng.normal(0, 0.7, 2 * n)
        coef = np.linalg.lstsq(np.column_stack([np.ones(2 * n), arm, x]), y, rcond=None)[0]
        xa, xb, ya, yb = x[:n], x[n:], y[:n], y[n:]
        xw = np.concatenate([xa - xa.mean(), xb - xb.mean()])
        yw = np.concatenate([ya - ya.mean(), yb - yb.mean()])
        theta = (xw * yw).sum() / (xw * xw).sum()
        assert (yb - theta * xb).mean() - (ya - theta * xa).mean() == pytest.approx(coef[1], abs=1e-10)


def test_app_estimator_with_pooled_theta_equals_the_regression_shrunk_by_the_arm_imbalance():
    """Der Schätzer der App (theta über beide Arme): Differenz = Arm-Koeffizient · S / (S + n/2 · Δx²), S = Quadratsumme von x innerhalb der Arme."""
    rng = np.random.default_rng(13)
    for n in (10, 50):
        for _ in range(20):
            x = rng.normal(0, 1, 2 * n)
            arm = np.r_[np.zeros(n), np.ones(n)]
            y = 1.1 * x - 0.4 * arm + rng.normal(0, 0.7, 2 * n)
            coef = np.linalg.lstsq(np.column_stack([np.ones(2 * n), arm, x]), y, rcond=None)[0]
            xa, xb = x[:n], x[n:]
            s_in = ((xa - xa.mean()) ** 2).sum() + ((xb - xb.mean()) ** 2).sum()
            res = E.analyze(y[None, :n], y[None, n:], xa[None, :], xb[None, :])
            assert float(res["cuped"]["diff"][0]) == pytest.approx(coef[1] * s_in / (s_in + n / 2 * (xb.mean() - xa.mean()) ** 2), abs=1e-10)


def test_variance_ratio_equals_one_minus_rho_squared():
    rng = np.random.default_rng(12)
    for rho in (0.3, 0.6, 0.85):
        reps, n = 5000, 50
        x = rng.normal(0, 1, (reps, 2 * n))
        y = rho * x + np.sqrt(1 - rho**2) * rng.normal(0, 1, (reps, 2 * n))
        res = E.analyze(y[:, :n], y[:, n:], x[:, :n], x[:, n:])
        ratio = res["cuped"]["diff"].var() / res["raw"]["diff"].var()
        assert ratio == pytest.approx(1 - rho**2, abs=0.05), rho


def test_welch_on_adjusted_values_equals_scipy():
    rng = np.random.default_rng(13)
    y_a, y_b = rng.normal(0, 1, (1, 30)), rng.normal(0.4, 1, (1, 30))
    x_a, x_b = y_a + rng.normal(0, 1, (1, 30)), y_b + rng.normal(0, 1, (1, 30))
    res = E.analyze(y_a, y_b, x_a, x_b)
    x = np.concatenate([x_a, x_b], axis=1)
    th = float(res["theta"][0])
    adj_a = y_a[0] - th * (x_a[0] - x.mean())
    adj_b = y_b[0] - th * (x_b[0] - x.mean())
    ref = stats.ttest_ind(adj_b, adj_a, equal_var=False)
    assert float(res["cuped"]["p"][0]) == pytest.approx(ref.pvalue, rel=1e-9)
    assert S.welch(adj_a, adj_b)["diff"] == pytest.approx(float(res["cuped"]["diff"][0]))


def test_cuped_keeps_level_and_coverage_on_normal_data():
    rng = np.random.default_rng(14)
    reps, n, effect = 5000, 40, 0.3
    x = rng.normal(0, 1, (reps, 2 * n))
    y = 0.6 * x + rng.normal(0, 0.8, (reps, 2 * n))
    aa = E.analyze(y[:, :n], y[:, n:], x[:, :n], x[:, n:])
    assert float((aa["cuped"]["p"] < 0.05).mean()) == pytest.approx(0.05, abs=0.012)
    y2 = y.copy()
    y2[:, n:] += effect
    res = E.analyze(y2[:, :n], y2[:, n:], x[:, :n], x[:, n:])
    covered = ((res["cuped"]["lo"] <= effect) & (effect <= res["cuped"]["hi"])).mean()
    assert float(covered) == pytest.approx(0.95, abs=0.012)
