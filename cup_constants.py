"""Konstanten: Vehikel, Regler-Grenzen, Farben, Presets. Das Vehikel (ein Standort-Fenster) ist das der ganzen Linie."""

# Vehikel: ein Standort, tägliche Nachbestellung (Order-up-to), Wiederbeschaffungszeit 2 Tage, Zentrallager unbegrenzt.
BASE_MEAN = 20.0          # mittlere Tagesnachfrage des Standorts (Stück)
DISP = 5                  # angenommene Dispersion der Nachfrage in der Bestellregel (ganzzahlig: Gamma(5) = Summe von 5 Exponentialzahlen)
LEAD = 2                  # Wiederbeschaffungszeit in Tagen
BURN_DAYS = 28            # Einschwingtage vor dem Auswertefenster (gleiche Regel wie im Fenster)
WINDOW_DAYS = 28          # Auswertefenster: vier Wochen = ein "Standort-Fenster"
Z_A = 1.0                 # Sicherheitsfaktor der bestehenden Regel A
ALPHA = 0.05

# Stück 6: Standorte sind verschieden. Die Bestellregel plant mit der Dispersion DISP; die wahre Dispersion eines Standorts
# weicht davon ab (persistente Standort-Eigenheit): das erzeugt dauerhafte Unterschiede im Servicegrad.
POPULATIONS = ("gleich", "verschieden", "sehr_verschieden")
POPULATION_SHAPES = {"gleich": (5,), "verschieden": (3, 4, 5, 6, 8), "sehr_verschieden": (2, 3, 4, 5, 6, 8, 12)}
POPULATION_LABELS = {"gleich": "Alle Standorte gleich", "verschieden": "Standorte verschieden",
                     "sehr_verschieden": "Standorte sehr verschieden"}
SITES_PER_POPULATION = 2000
PRE_WINDOWS = 6           # Vorperioden-Fenster je Standort unter Regel A
POST_WINDOWS = 8          # Nachperioden-Fenster je Standort und Regel
Z_GRID = (1.2, 1.4, 1.6, 1.8)   # Sicherheitsfaktoren der Regel B im Vorrat (1,0 = A/A)
Z_MIN, Z_MAX, DEFAULT_Z, Z_STEP = 1.0, 1.8, 1.2, 0.2
N_MIN, N_MAX, DEFAULT_N, N_STEP = 10, 100, 50, 10       # Standorte je Arm
L_MIN, L_MAX, DEFAULT_L = 1, PRE_WINDOWS, 4             # Fenster der Vorperiode (Mittel als Kovariate)
COV_MODES = ("vorab", "gleichzeitig")
COV_LABELS = {"vorab": "Vorperiode (vor der Zuteilung gemessen)", "gleichzeitig": "Zweites Fenster unter der zugeteilten Regel"}
SEED_MAX, DEFAULT_SEED = 999999, 16          # Seed 16: ein Fall, in dem CUPED das Ergebnis knapp über die 5-%-Schwelle hebt
LIVE_REPS = 1000

COLOR_A = "#4c78a8"
COLOR_B = "#2F6B65"
COLOR_TRUTH = "#d95f02"
COLOR_MISS = "#c0392b"
COLOR_OK = "rgba(120,120,120,0.55)"

PRESETS = {
    "Verschiedene Standorte, Vorperiode von 4 Fenstern (Voreinstellung)": {"z": DEFAULT_Z, "n": DEFAULT_N, "l": DEFAULT_L, "pop": 1,
                                                                        "cov": 0, "seed": DEFAULT_SEED},
    "Alle Standorte gleich: nichts zu gewinnen": {"z": DEFAULT_Z, "n": DEFAULT_N, "l": DEFAULT_L, "pop": 0, "cov": 0,
                                                  "seed": DEFAULT_SEED},
    "Sehr verschiedene Standorte, lange Vorperiode": {"z": DEFAULT_Z, "n": DEFAULT_N, "l": 6, "pop": 2, "cov": 0,
                                                      "seed": DEFAULT_SEED},
    "Die Falle: Kovariate nach der Zuteilung": {"z": 1.4, "n": DEFAULT_N, "l": DEFAULT_L, "pop": 2, "cov": 1, "seed": DEFAULT_SEED},
}
PRESET_ORDER = tuple(PRESETS)
PRESET_HELP = {
    "Verschiedene Standorte, Vorperiode von 4 Fenstern (Voreinstellung)": "Sicherheitsfaktor 1,2, 50 Standorte je Arm, Vorperiode von vier Fenstern als Kovariate.",
    "Alle Standorte gleich: nichts zu gewinnen": "Die Standorte unterscheiden sich nicht dauerhaft: die Vorperiode sagt nichts voraus, CUPED bringt nichts.",
    "Sehr verschiedene Standorte, lange Vorperiode": "Große dauerhafte Unterschiede und sechs Fenster Vorperiode: hier ist der Gewinn am größten.",
    "Die Falle: Kovariate nach der Zuteilung": "Die Kovariate wird nach der Zuteilung unter der zugeteilten Regel gemessen: sie nimmt einen Teil des Effekts mit.",
}


def fmt_pct(x, digits=1):
    """Anteil (0..1) als Prozentzahl mit Dezimalkomma, z. B. 0,934 -> '93,4 %'."""
    return f"{100 * x:.{digits}f}".replace(".", ",") + " %"


def fmt_pp(x, digits=2):
    """Differenz in Prozentpunkten (aus Anteilen 0..1) mit Vorzeichen und Dezimalkomma."""
    return f"{100 * x:+.{digits}f}".replace(".", ",") + " Prozentpunkte"


def fmt_pkt(x, digits=1):
    """Kurzform für enge Kacheln: '+4,0 Pkt.' (Differenz in Prozentpunkten, aus Anteilen 0..1)."""
    return f"{100 * x:+.{digits}f}".replace(".", ",") + " Pkt."


def fmt_num(x, digits=1):
    return f"{x:.{digits}f}".replace(".", ",")


def fmt_int(x):
    """Ganzzahl mit Leerzeichen als Tausendertrenner."""
    return f"{int(x):,}".replace(",", " ")
