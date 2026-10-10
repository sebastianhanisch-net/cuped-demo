"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Scrollen auf dem Handy nicht zoomt."""

import numpy as np
import plotly.graph_objects as go

import cup_constants as C

_LAYOUT = dict(margin=dict(l=10, r=10, t=40, b=10), height=340, legend=dict(orientation="h", y=-0.25))


def _finish(fig, title, xtitle=None, ytitle=None, **extra):
    fig.update_layout(title=dict(text=title, x=0), xaxis=dict(title=xtitle, fixedrange=True),
                      yaxis=dict(title=ytitle, fixedrange=True), **{**_LAYOUT, **extra})
    return fig


def build_scatter(x_a, y_a, x_b, y_b, theta):
    """Kovariate (x) gegen Ergebnis (y) je Standort, nach Arm gefärbt; Linie: die Steigung theta, mit der CUPED anpasst."""
    fig = go.Figure()
    for x, y, name, color in ((x_a, y_a, "Regel A", C.COLOR_A), (x_b, y_b, "Regel B", C.COLOR_B)):
        fig.add_trace(go.Scatter(x=100 * np.asarray(x), y=100 * np.asarray(y), mode="markers", name=name,
                                 marker=dict(color=color, size=8, opacity=0.7)))
    xs = 100 * np.concatenate([x_a, x_b])
    ys = 100 * np.concatenate([y_a, y_b])
    x0 = np.array([xs.min(), xs.max()])
    fig.add_trace(go.Scatter(x=x0, y=ys.mean() + theta * (x0 - xs.mean()), mode="lines", name="Steigung theta",
                             line=dict(color=C.COLOR_TRUTH, width=2, dash="dash")))
    return _finish(fig, "Was die Kovariate über das Ergebnis verrät", "Kovariate (Servicegrad in %)", "Ergebnis (Servicegrad in %)")


def build_intervals(raw, cuped, truth):
    """Beide 95-%-Intervalle des einen Experiments untereinander; senkrecht: Null und die wahre Wirkung (Punkte)."""
    fig = go.Figure()
    for y, res, name, color in ((1, raw, "Roh", C.COLOR_A), (0, cuped, "CUPED", C.COLOR_B)):
        fig.add_trace(go.Scatter(x=[100 * res["diff"]], y=[y], mode="markers", name=name,
                                 error_x=dict(type="data", symmetric=False, array=[100 * (res["hi"] - res["diff"])],
                                              arrayminus=[100 * (res["diff"] - res["lo"])], thickness=3, width=10, color=color),
                                 marker=dict(color=color, size=13)))
    fig.add_vline(x=0, line=dict(color="gray", width=1.5), annotation_text="kein Unterschied", annotation_position="top")
    fig.add_vline(x=100 * truth, line=dict(color=C.COLOR_TRUTH, width=2, dash="dash"), annotation_text="wahre Wirkung",
                  annotation_position="bottom")
    fig.update_yaxes(tickmode="array", tickvals=[0, 1], ticktext=["CUPED", "Roh"], range=[-0.7, 1.7])
    return _finish(fig, "Differenz B minus A mit 95-%-Intervall", "Prozentpunkte Servicegrad", None, height=240)


def build_distributions(raw_diffs, cuped_diffs, truth):
    """Verteilung der geschätzten Differenz in vielen Wiederholungen, roh gegen CUPED."""
    fig = go.Figure()
    for d, name, color in ((raw_diffs, "Roh", C.COLOR_A), (cuped_diffs, "CUPED", C.COLOR_B)):
        fig.add_trace(go.Histogram(x=100 * np.asarray(d), name=name, marker_color=color, opacity=0.6, nbinsx=40))
    fig.update_layout(barmode="overlay")
    fig.add_vline(x=100 * truth, line=dict(color=C.COLOR_TRUTH, width=2, dash="dash"), annotation_text="wahre Wirkung",
                  annotation_position="top right")
    return _finish(fig, "Geschätzte Differenz in vielen Wiederholungen", "Prozentpunkte Servicegrad (B minus A)", "Experimente")


def build_gain(points):
    """Varianzverhältnis (CUPED / roh) gegen die Länge der Vorperiode, eine Linie je Population. points: {Pop: [(L, Verh.)]}."""
    colors = {"gleich": "#7f7f7f", "verschieden": C.COLOR_A, "sehr_verschieden": C.COLOR_B}
    fig = go.Figure()
    for pop, pts in points.items():
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers",
                                 name=C.POPULATION_LABELS[pop], line=dict(color=colors[pop], width=3)))
    fig.add_hline(y=1.0, line=dict(color="gray", dash="dot"), annotation_text="kein Gewinn", annotation_position="top right")
    fig.update_yaxes(range=[0.5, 1.1])
    return _finish(fig, "Varianz der Schätzung mit CUPED, im Verhältnis zur Roh-Schätzung", "Fenster der Vorperiode",
                   "Varianzverhältnis")
