"""Varianzreduktion mit Vorab-Wissen: CUPED - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Sechstes Stück der Konzepte-Linie "Experimente und Wirkungsmessung": Wenn Standorte dauerhaft verschieden sind, sagt ihr
Servicegrad aus der Zeit vor dem Experiment etwas über den Servicegrad im Experiment. CUPED nutzt das, um die Streuung
der Schätzung zu senken und damit Standorte und Zeit zu sparen. Gemessen wird, wann es hilft, wie viel, und die Falle, die
Kovariate erst nach der Zuteilung zu messen. Siehe README.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import cup_constants as C
from cup_evaluation import load_sites, nearest_z, run_one, sites_needed, summarize, true_effect
from cup_presets import (apply_preset, bounds, init_session_state_defaults, load_permalink_settings, randomize_seed,
                         sync_query_params)
from cup_visualization import build_distributions, build_gain, build_intervals, build_scatter

st.set_page_config(page_title="CUPED – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _sites():
    return load_sites()


@st.cache_data(show_spinner=False)
def _one(pop, z, n, l, mode, seed):
    return run_one(_sites(), {"pop": pop, "z": z, "n": n, "l": l, "mode": mode, "seed": seed})


@st.cache_data(show_spinner=False)
def _many(pop, z, n, l, mode):
    return summarize(_sites(), pop, z, n, l, mode, reps=C.LIVE_REPS)


@st.cache_data(show_spinner=False)
def _gain(z, n):
    sites = _sites()
    out = {}
    for pop in C.POPULATIONS:
        out[pop] = [(l, summarize(sites, pop, z, n, l, "vorab", reps=C.LIVE_REPS, tag=7)["var_ratio"])
                    for l in range(C.L_MIN, C.L_MAX + 1)]
    return out


st.title("🎯 Varianzreduktion mit Vorab-Wissen: CUPED")
st.markdown(
    """
Im A/B-Test sind die Standort-Fenster das Rauschen: zwei Standorte unterscheiden sich im Servicegrad schon **vor** dem
Experiment, und dieser Unterschied verdeckt die Wirkung der Regel. **CUPED** (kontrolliertes Experiment mit Daten aus der Zeit
davor) zieht den Teil des Ergebnisses ab, den man aus dem Servicegrad **vor dem Experiment** voraussagen kann. Unterscheiden sich die Standorte
dauerhaft, sinkt die Streuung (die Schätzung bleibt bei genügend Standorten praktisch unverzerrt) und man braucht weniger
Standorte. Die Demo misst, **wann das
wirklich hilft**, wie viel es bringt und woran es scheitert.
"""
)
st.caption(
    "Sechstes Stück der Linie „Experimente und Wirkungsmessung“, aufbauend auf "
    "[ab-test-demo](https://sebastianhanisch-ab-test-demo.streamlit.app/) und "
    "[test-power-demo](https://sebastianhanisch-test-power-demo.streamlit.app/). Neu gegenüber den Vorgängern: die Standorte "
    "sind **dauerhaft verschieden** (jeder hat eine eigene Nachfrage-Streuung, die die Bestellregel nicht kennt) und werden "
    "schon vor dem Experiment gemessen. Jedes Folgestück hebt eine der Annahmen unter „Wo die Annahmen enden“ auf."
)

with st.expander("So funktioniert CUPED", expanded=True):
    st.markdown(
        """
- **Kovariate:** das Mittel des Servicegrads eines Standorts in L Fenstern **vor** der Zuteilung (unter Regel A).
- **Anpassung:** Ergebnis − θ · (Kovariate − Mittel aller Kovariaten), mit θ = Kovarianz / Varianz der Kovariate. Weil die
  Kovariate vor der Zuteilung feststeht, ist sie von der Regel unabhängig und verzerrt die Wirkung höchstens wenig (bei
  vielen Standorten verschwindend).
- **Gewinn:** die Varianz der Schätzung sinkt auf etwa das (1 − ρ²)-Fache, ρ = Korrelation von Kovariate und Ergebnis. Ohne dauerhafte
  Unterschiede zwischen den Standorten ist ρ gleich null und es gibt nichts zu gewinnen.
- **Die Falle:** misst man die Kovariate erst nach der Zuteilung (unter der zugeteilten Regel), enthält sie schon einen Teil
  der Wirkung, und CUPED zieht ihn mit ab.
        """
    )

st.caption("🎯 Schnellstart – ein Beispielszenario laden:")
preset_cols = st.columns(len(C.PRESET_ORDER))
for i, name in enumerate(C.PRESET_ORDER):
    with preset_cols[i]:
        st.button(name, key=f"preset_{i}", width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP[name])
st.caption(
    "🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen."
)

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    st.header("⚙️ Einstellungen")
    st.markdown("**Wahrheit**")
    pop_index = st.radio("Wie verschieden sind die Standorte?", options=list(range(len(C.POPULATIONS))), key="pop_radio",
                         format_func=lambda i: C.POPULATION_LABELS[C.POPULATIONS[i]],
                         help="Dauerhafte Unterschiede im Servicegrad, weil die wahre Nachfrage-Streuung von der Planannahme abweicht.")
    z = st.slider("Sicherheitsfaktor z von Regel B", *bounds("z_slider"), step=C.Z_STEP, key="z_slider", format="%.1f",
                  help="Regel A fährt z = 1,0. Bei z = 1,0 ist es ein A/A-Test ohne Wirkung.")
    st.markdown("**Experiment**")
    n = st.slider("Standorte je Arm", *bounds("n_slider"), step=C.N_STEP, key="n_slider",
                  help="Jeder Standort liefert ein Fenster unter der zugeteilten Regel.")
    l = st.slider("Fenster der Vorperiode", *bounds("l_slider"), step=1, key="l_slider",
                  help="Wie viele Fenster vor der Zuteilung gemittelt werden. Mehr Fenster, weniger Rauschen in der Kovariate.")
    cov_index = st.radio("Wann wird die Kovariate gemessen?", options=list(range(len(C.COV_MODES))), key="cov_radio",
                         format_func=lambda i: C.COV_LABELS[C.COV_MODES[i]],
                         help="Nur die Vorperiode ist unabhängig von der Zuteilung.")
    seed = st.number_input("Zufalls-Seed", min_value=bounds("seed_input")[0], max_value=bounds("seed_input")[1], step=1,
                           key="seed_input", help="Bestimmt die Standorte und Fenster des einen Experiments unten.")
    st.button("🎲 Neues Experiment würfeln", on_click=randomize_seed)

z, n, l, seed = nearest_z(float(z)), int(n), int(l), int(seed)
pop = C.POPULATIONS[int(pop_index)]
mode = C.COV_MODES[int(cov_index)]
sync_query_params({"z_slider": z, "n_slider": n, "l_slider": l, "pop_radio": int(pop_index), "cov_radio": int(cov_index),
                   "seed_input": seed})

sites = _sites()
truth = true_effect(sites, pop, z)
aa = z <= C.Z_A

# --- Ein Experiment ---------------------------------------------------------------------------------------------------------------------
st.markdown("---")
st.markdown("## 🧪 Ein Experiment")
one = _one(pop, z, n, l, mode, seed)
raw, cu = one["raw"], one["cuped"]
st.caption(
    f"{n} Standorte je Arm, {C.POPULATION_LABELS[pop].lower()}; Regel B mit z = {C.fmt_num(z)}"
    + (" (gleich wie A)" if aa else f", wahre Wirkung **{C.fmt_pp(truth)}**")
    + f". Kovariate: {C.COV_LABELS[mode].lower()}" + (f", Mittel von {l} Fenstern." if mode == "vorab" else ".")
)
row1, row2 = st.columns(2), st.columns(2)
row1[0].metric("Roh: Differenz", C.fmt_pkt(raw["diff"], 2), help="Welch-Test auf die Ergebnisse allein.")
row1[1].metric("CUPED: Differenz", C.fmt_pkt(cu["diff"], 2), help="Welch-Test auf die angepassten Ergebnisse.")
row2[0].metric("Roh: Breite des Intervalls", C.fmt_pkt(raw["hi"] - raw["lo"], 2).replace("+", ""))
row2[1].metric("CUPED: Breite des Intervalls", C.fmt_pkt(cu["hi"] - cu["lo"], 2).replace("+", ""),
               delta=f"Varianz × {(cu['hi'] - cu['lo']) ** 2 / (raw['hi'] - raw['lo']) ** 2:.2f}".replace(".", ","),
               delta_color="off", delta_arrow="off")
left, right = st.columns(2)
with left:
    st.plotly_chart(build_scatter(one["x_a"], one["y_a"], one["x_b"], one["y_b"], one["theta"]), width="stretch",
                    key=f"scatter_{pop}_{z}_{n}_{l}_{mode}_{seed}")
with right:
    st.plotly_chart(build_intervals(raw, cu, truth), width="stretch", key=f"intervals_{pop}_{z}_{n}_{l}_{mode}_{seed}")
    st.caption(f"Korrelation von Kovariate und Ergebnis in diesem Experiment: {C.fmt_num(one['rho'], 2)}; θ = "
               f"{C.fmt_num(one['theta'], 2)}.")

# --- Viele Experimente -----------------------------------------------------------------------------------------------------------------
st.markdown("---")
st.subheader("📐 Tausend Experimente: was bringt es wirklich?")
many = _many(pop, z, n, l, mode)
c = st.columns(2)
c[0].metric("Varianz der Schätzung (CUPED / roh)", C.fmt_num(many["var_ratio"], 2),
            help="Vorhersage 1 − ρ² = " + C.fmt_num(1 - many["rho_sq"], 2))
c[1].metric("Mittlere Korrelation ρ", C.fmt_num(many["rho"], 2), help="Zwischen Kovariate und Ergebnis, über alle 2n Standorte.")
c2 = st.columns(2)
c2[0].metric("Teststärke roh" if not aa else "Fehlalarm roh", C.fmt_pct(many["raw"]["reject"]))
c2[1].metric("Teststärke CUPED" if not aa else "Fehlalarm CUPED", C.fmt_pct(many["cuped"]["reject"]))
c3 = st.columns(2)
c3[0].metric("Verzerrung roh", C.fmt_pkt(many["raw"]["bias"], 2))
c3[1].metric("Verzerrung CUPED", C.fmt_pkt(many["cuped"]["bias"], 2),
             help="Mittlere Schätzung minus wahre Wirkung; bei gültiger Kovariate sollte sie nahe null sein (bei wenigen Standorten leicht zur Null verzerrt).")
st.plotly_chart(build_distributions(many["raw"]["diffs"], many["cuped"]["diffs"], truth), width="stretch",
                key=f"dist_{pop}_{z}_{n}_{l}_{mode}")

if mode == "gleichzeitig" and not aa:
    st.error(
        f"**Die Kovariate wurde nach der Zuteilung gemessen.** CUPED schätzt im Mittel {C.fmt_pp(many['cuped']['mean'])} "
        f"statt {C.fmt_pp(truth)}: **{C.fmt_pct(-many['cuped']['bias'] / truth, 0)} der Wirkung gehen verloren**, die Teststärke "
        f"fällt von {C.fmt_pct(many['raw']['reject'], 0)} auf {C.fmt_pct(many['cuped']['reject'], 0)}. Das Schlimme: bei gleichen "
        "Regeln (z = 1,0) bleibt die Fehlalarmrate unauffällig, der Fehler ist an keinem A/A-Test zu sehen."
    )
elif pop == "gleich":
    st.warning(
        f"**Die Standorte sind alle gleich, die Vorperiode sagt nichts voraus** (ρ = {C.fmt_num(many['rho'], 2)}). Die Varianz "
        f"sinkt nicht ({C.fmt_num(many['var_ratio'], 2)}); CUPED bringt nichts; bei genügend Standorten schadet es auch kaum."
    )
elif not aa:
    eff = many["truth"]
    n_raw = sites_needed(many["sd_y"], eff)
    n_cu = sites_needed(many["sd_y"] * np.sqrt(many["var_ratio"]), eff)
    st.success(
        f"Die Varianz der Schätzung sinkt auf das **{C.fmt_num(many['var_ratio'], 2)}-Fache** (1 − ρ² = "
        f"{C.fmt_num(1 - many['rho_sq'], 2)}). Die Teststärke steigt von {C.fmt_pct(many['raw']['reject'], 0)} auf "
        f"{C.fmt_pct(many['cuped']['reject'], 0)}. Für 80 % Teststärke braucht man mit CUPED etwa **{n_cu}** statt "
        f"**{n_raw}** Standorte je Arm. Verzerrung der Schätzung: {C.fmt_pkt(many['cuped']['bias'], 2)}."
    )
else:
    st.info(f"Bei z = 1,0 ist die Fehlalarmrate roh {C.fmt_pct(many['raw']['reject'])} und mit CUPED "
            f"{C.fmt_pct(many['cuped']['reject'])}: beide halten sie ungefähr bei 5 %.")

# --- Wie viel bringt die Vorperiode? ---------------------------------------------------------------------------------------------------------
st.markdown("---")
st.subheader("📏 Wie viel bringt eine längere Vorperiode?")
with st.spinner("Rechne …"):
    gain = _gain(z, n)
st.plotly_chart(build_gain(gain), width="stretch", key=f"gain_{z}_{n}")
best = gain["sehr_verschieden"][-1][1]
st.info(
    f"Bei sehr verschiedenen Standorten sinkt die Varianz mit sechs Vorperioden-Fenstern auf das **{C.fmt_num(best, 2)}-Fache**; "
    "mit einem einzigen Fenster nur auf "
    f"{C.fmt_num(gain['sehr_verschieden'][0][1], 2)}. Der Gewinn **sättigt**: die Obergrenze setzt das Rauschen im Ergebnis, nicht "
    "in der Vorperiode. Bei gleichen Standorten bringt keine Länge etwas."
)

# --- Grenzen ---------------------------------------------------------------------------------------------------------------------------------
st.markdown("---")
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die Standorte sind dauerhaft verschieden** | Sonst ist die Vorperiode wertlos (ρ = 0) und CUPED bringt nichts. | (dieses Stück) |
| **Die Kovariate steht vor der Zuteilung fest** | Eine Kovariate, auf die die Regel wirkt, nimmt Wirkung mit; das bleibt in einem A/A-Test unsichtbar. | (dieses Stück) |
| **Eine lineare Anpassung genügt** | Stärkere Zusammenhänge brauchen mehr als die Gerade; ein gelerntes Modell (CUPAC) schlug sie in der Vorab-Messreihe nicht. | (nicht Teil der Linie) |
| **Ein Test, eine Kennzahl** | Mehrere Kennzahlen mit je eigener Kovariate vervielfachen die Tests. | Viele Kennzahlen: Mehrfachtests und Gewinnerfluch |
| **Die Einheiten sind unabhängig** | Teilen sich Standorte Kundschaft oder Lager, braucht es andere Verfahren. | Interferenz und Switchback |
| **Es gibt eine Vorperiode** | Neue Standorte haben keine; dann braucht es andere Vorab-Merkmale. | Differenz-von-Differenzen und synthetische Kontrolle |
"""
)
st.caption(
    "Die Zahlen stammen aus dem erfundenen Vehikel dieses Stücks. Die Standort-Eigenheit ist die wahre Nachfrage-Streuung; in "
    "einem Betrieb sind es Lage, Kundenstruktur oder Personal."
)

st.markdown("---")
with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**CUPED (Deng, Xu, Kohavi, Walker 2013).** Mit Ergebnis $Y$, Kovariate $X$ vor der Zuteilung und
$\theta = \operatorname{Cov}(X, Y)/\operatorname{Var}(X)$ ist $\tilde Y = Y - \theta\,(X - \bar X)$ bei bekanntem $\theta$ unverzerrt (mit geschätztem näherungsweise) für dieselbe
Wirkung und hat die Varianz $\operatorname{Var}(Y)\,(1 - \rho^2)$ mit $\rho = \operatorname{Corr}(X, Y)$. Die Differenz der
Mittelwerte von $\tilde Y$ in beiden Armen ist der CUPED-Schätzer.

**Bedingung.** $X$ darf nicht von der Zuteilung abhängen. Hängt sie ab ($X$ unter der zugeteilten Regel gemessen), zieht
$\theta(\bar X_B - \bar X_A)$ einen Teil der Wirkung ab: der Schätzer ist verzerrt, auch wenn der A/A-Test ($\Delta = 0$) normal
aussieht.

**Standorte je Arm für die Teststärke $1-\beta$.** $n = (z_{1-\alpha/2} + z_{1-\beta})^2\, 2\sigma^2/\Delta^2$ mit
$\sigma^2$ der Varianz der angepassten Ergebnisse; CUPED senkt $\sigma^2$ auf etwa das $(1 - \rho^2)$-Fache.

**Vorperiode.** Das Mittel von $L$ Fenstern hat die Varianz $\sigma_s^2 + \sigma_\varepsilon^2/L$ aus Standort-Streuung und
Fenster-Rauschen; $\rho$ wächst mit $L$ und sättigt bei $\sigma_s/\sqrt{\sigma_s^2 + \sigma_\varepsilon^2}$.

Implementiert in `cup_evaluation.py` (Ziehung, Roh- und CUPED-Schätzer), `cup_stats.py` (Welch, Normalformel),
`cup_vehicle.py` (Standort-Fenster mit Eigenheit), `generate_precomputed.py` (Standort-Populationen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Experimente und Wirkungsmessung: A/B bis Logdaten](https://sebastianhanisch.net/konzepte-experimente-wirkungsmessung.html)."
)
