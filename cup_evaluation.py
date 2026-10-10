"""Auswertung: CUPED (Varianzreduktion mit einer Vorab-Kovariate) auf einer Population verschiedener Standorte.

Ein Standort hat eine persistente Eigenheit (wahre Nachfrage-Dispersion, die die Bestellregel nicht kennt) und damit einen
dauerhaft eigenen Servicegrad. Ein Experiment zieht 2n Standorte, teilt sie per Münzwurf-Reihenfolge auf A und B und beobachtet je
Standort ein Nachperioden-Fenster unter der zugeteilten Regel. Die Kovariate ist das Mittel von L Vorperioden-Fenstern unter A.
Wahrheit: Mittel der Standort-Wirkungen (Mittel der Nachperioden-Fenster B minus A) über die ganze Population."""

import json
from pathlib import Path

import numpy as np

import cup_constants as C
import cup_stats as S
from cup_rng import uniform_block

PRECOMPUTED = Path(__file__).resolve().parent / "precomputed_sites.json"


def load_sites(path=PRECOMPUTED):
    """{Population: dict(shape (P,), pre (P, 6), post_a (P, 8), post_b {z: (P, 8)})}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for name, d in data["populations"].items():
        out[name] = {"shape": np.asarray(d["shape"]), "pre": np.asarray(d["pre"], dtype=float),
                     "post_a": np.asarray(d["post_a"], dtype=float),
                     "post_b": {round(float(k), 1): np.asarray(v, dtype=float) for k, v in d["post_b"].items()}}
    return out


def nearest_z(z):
    grid = (C.Z_A,) + tuple(C.Z_GRID)
    return min(grid, key=lambda g: abs(g - z))


def true_effect(sites, pop, z):
    """Wahre mittlere Wirkung von Regel B gegenüber A in der Population (Anteil; bei z = 1,0 genau 0)."""
    z = nearest_z(z)
    if z <= C.Z_A:
        return 0.0
    d = sites[pop]
    return float((d["post_b"][z].mean(axis=1) - d["post_a"].mean(axis=1)).mean())


def _ints(upper, count, seed):
    return np.minimum((uniform_block(seed, count) * upper).astype(np.int64), upper - 1)


def draw(sites, pop, z, n, l, mode, reps, seed):
    """Ein Experiment je Zeile: n Standorte je Arm, Ergebnis = ein Nachperioden-Fenster unter der zugeteilten Regel,
    Kovariate = Mittel von l Vorperioden-Fenstern ("vorab") oder ein zweites Fenster unter der zugeteilten Regel
    ("gleichzeitig"). Rückgabe: y_a, y_b, x_a, x_b mit Form (reps, n)."""
    z = nearest_z(z)
    d = sites[pop]
    p = len(d["shape"])
    count = reps * 2 * n
    site = _ints(p, count, seed).reshape(reps, 2 * n)
    w = _ints(C.POST_WINDOWS, count, seed + 1).reshape(reps, 2 * n)
    w2 = (w + 1) % C.POST_WINDOWS
    post_b = d["post_a"] if z <= C.Z_A else d["post_b"][z]
    is_b = np.arange(2 * n)[None, :] >= n
    y = np.where(is_b, post_b[site, w], d["post_a"][site, w])
    if mode == "vorab":
        x = d["pre"][:, :l].mean(axis=1)[site]
    elif mode == "gleichzeitig":
        x = np.where(is_b, post_b[site, w2], d["post_a"][site, w2])
    else:
        raise ValueError(mode)
    return y[:, :n], y[:, n:], x[:, :n], x[:, n:]


def analyze(y_a, y_b, x_a, x_b, conf=0.95):
    """Roh-Schätzer und CUPED-Schätzer je Experiment (Arrays der Länge reps). theta = Kovarianz / Varianz der Kovariate über
    beide Arme zusammen (Mittel über alle 2n Standorte als Zentrierung)."""
    x = np.concatenate([x_a, x_b], axis=1)
    y = np.concatenate([y_a, y_b], axis=1)
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = (xc * yc).sum(axis=1) / (xc * xc).sum(axis=1)
    theta = np.where(np.isfinite(theta), theta, 0.0)
    adj_a = y_a - theta[:, None] * (x_a - x.mean(axis=1, keepdims=True))
    adj_b = y_b - theta[:, None] * (x_b - x.mean(axis=1, keepdims=True))
    raw = S.welch_batch(y_a, y_b, conf)
    cuped = S.welch_batch(adj_a, adj_b, conf)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (xc * yc).sum(axis=1) / np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))
    return {"raw": raw, "cuped": cuped, "theta": theta, "rho": np.where(np.isfinite(rho), rho, 0.0)}


def experiment_seed(pop, z, n, l, mode, tag=0):
    return (19_000_000 + 10_007 * C.POPULATIONS.index(pop) + 1_009 * int(round(z * 10)) + 131 * n + 17 * l
            + 3_001 * C.COV_MODES.index(mode) + 13 * tag)


def summarize(sites, pop, z, n, l, mode, reps=C.LIVE_REPS, tag=0):
    """Viele Experimente: Verzerrung, Streuung, Varianzverhältnis, Teststärke (bzw. Fehlalarm bei z = 1,0), Abdeckung."""
    z = nearest_z(z)
    y_a, y_b, x_a, x_b = draw(sites, pop, z, n, l, mode, reps, experiment_seed(pop, z, n, l, mode, tag))
    res = analyze(y_a, y_b, x_a, x_b)
    truth = true_effect(sites, pop, z)
    out = {"pop": pop, "z": z, "n": n, "l": l, "mode": mode, "reps": reps, "truth": truth}
    for name in ("raw", "cuped"):
        r = res[name]
        out[name] = {
            "mean": float(r["diff"].mean()), "bias": float(r["diff"].mean() - truth), "sd": float(r["diff"].std(ddof=1)),
            "reject": float((r["p"] < C.ALPHA).mean()),
            "coverage": float(((r["lo"] <= truth) & (truth <= r["hi"])).mean()),
            "width": float((r["hi"] - r["lo"]).mean()),
            "diffs": r["diff"], "p": r["p"],
        }
    out["var_ratio"] = (out["cuped"]["sd"] / out["raw"]["sd"]) ** 2
    out["rho"] = float(res["rho"].mean())
    out["rho_sq"] = float((res["rho"] ** 2).mean())
    out["theta"] = float(res["theta"].mean())
    out["sd_y"] = float(np.concatenate([y_a, y_b], axis=1).std(ddof=1))
    return out


def sites_needed(sd_per_arm, effect, power=0.8, alpha=C.ALPHA):
    """Normalformel: Standorte je Arm für die Teststärke `power` bei gleicher Streuung in beiden Armen."""
    return S.n_per_arm_normal(effect, sd_per_arm, sd_per_arm, alpha, power)


def run_one(sites, settings):
    """Das eine Experiment der Seitenleiste."""
    s = settings
    y_a, y_b, x_a, x_b = draw(sites, s["pop"], s["z"], s["n"], s["l"], s["mode"], 1, 1_000_003 * (s["seed"] + 1) + 5)
    res = analyze(y_a, y_b, x_a, x_b)
    return {"y_a": y_a[0], "y_b": y_b[0], "x_a": x_a[0], "x_b": x_b[0],
            "raw": {k: float(v[0]) for k, v in res["raw"].items()}, "cuped": {k: float(v[0]) for k, v in res["cuped"].items()},
            "theta": float(res["theta"][0]), "rho": float(res["rho"][0]), "truth": true_effect(sites, s["pop"], s["z"])}
