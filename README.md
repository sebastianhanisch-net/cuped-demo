# Varianzreduktion mit Vorab-Wissen: CUPED – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-cuped-demo.streamlit.app/)**

Interaktive Demo zur **Varianzreduktion mit einer Vorab-Kovariate**. **Sechstes Stück der Konzepte-Linie „Experimente und
Wirkungsmessung“** im Portfolio von [Sebastian Hanisch](https://sebastianhanisch.net) (Operations Research und Machine
Learning), Kind des [Stücks zur Teststärke](https://github.com/sebastian-hanisch/test-power-demo): wer weniger Streuung hat,
braucht weniger Standorte. Das Vehikel ist dasselbe (Standort mit täglicher Nachbestellung, Regel A gegen Regel B,
Servicegrad), mit einer Erweiterung: die **Standorte sind dauerhaft verschieden** und werden schon vor dem Experiment
gemessen.

## Kernfrage

Wann hilft es, den Servicegrad eines Standorts aus der Zeit vor dem Experiment abzuziehen, wie viel bringt es, und woran
scheitert es?

## Modell und Methodik

- **Standort-Eigenheit** (`generate_precomputed.py`): die Bestellregel plant mit einer Nachfrage-Dispersion von 5; die wahre
  Dispersion eines Standorts weicht ab (drei Populationen: *alle gleich* = 5; *verschieden* = 3, 4, 5, 6, 8; *sehr verschieden*
  = 2, 3, 4, 5, 6, 8, 12). Das erzeugt dauerhafte Unterschiede im Servicegrad.
- **Vorrat:** je Population 2 000 Standorte mit 6 Vorperioden-Fenstern unter Regel A und 8 Nachperioden-Fenstern je Regel
  (SplitMix64, jedes Fenster ein eigener Strom). Wahrheit: Mittel der Standort-Wirkungen über die Population.
- **Experiment:** n Standorte je Arm, ein Nachperioden-Fenster unter der zugeteilten Regel; Kovariate = Mittel von L
  Vorperioden-Fenstern (oder, als Falle, ein zweites Fenster unter der zugeteilten Regel).
- **CUPED** (`cup_evaluation.analyze`): θ = Kovarianz / Varianz der Kovariate über beide Arme, Ergebnis − θ·(Kovariate − Mittel);
  Welch-Test auf den angepassten Werten. Deng u. a. (2013) nennen dieses gemeinsame θ als einfachsten Weg; bei wenigen
  Standorten zieht es die Schätzung etwas zur Null.

## Befunde (gemessen, keine Behauptungen)

Die Zahlen der Tabelle stehen in `tests/test_claims.py` (3 000 Experimente je Zelle, soweit nicht anders genannt; Monte-Carlo-Fehler
der Raten bei 3 000 Experimenten bis etwa ±2 Prozentpunkte). Die App rechnet mit 1 000 Experimenten, ihre Anzeigen weichen deshalb etwas ab.
Sicherheitsfaktor 1,2, 50 Standorte je Arm, wenn nicht anders genannt.

| Frage | Befund |
|---|---|
| Wie verschieden sind die Standorte? | Streuung des Standort-Mittels aus 8 Fenstern: **1,8**, **3,1** und **4,6 Prozentpunkte** (gleich, verschieden, sehr verschieden). Bei „gleich“ ist das reines Fenster-Rauschen. |
| Hilft CUPED, wenn alle Standorte gleich sind? | **Nein.** Varianzverhältnis **0,99**; die Vorperiode sagt nichts voraus (ρ nahe null). |
| Wie viel hilft es bei verschiedenen Standorten? | Varianz auf das **0,95-Fache** mit einem Vorperioden-Fenster, **0,91** mit sechs. |
| Und bei sehr verschiedenen? | **0,85** mit einem Fenster, **0,745** mit vier und mit sechs; die App zeigt bei vier Fenstern **0,77**. Dass vier und sechs hier gleich sind, ist Zufall dieses Laufs: bei 100 000 Experimenten sind es **0,86**, **0,76** und **0,73** (ein, vier, sechs Fenster), der Zuwachs wird mit jedem Fenster kleiner. Die Vorhersage 1 − ρ² ist bei vier Fenstern **0,77** (ρ = **0,47**). |
| Was heißt das für die Teststärke? | Bei sehr verschiedenen Standorten und vier Fenstern von **28,0 %** auf **33,9 %** (sechs Fenster: **35,7 %**); bei nur verschiedenen praktisch gleich (plus 0,7 Punkte). |
| Wie viele Standorte spart das? | Für 80 % Teststärke bei sehr verschiedenen Standorten statt **207** etwa **155** je Arm (die App zeigt **159** statt 207, bei 100 000 Experimenten sind es **158** statt **208**); bei verschiedenen statt **131** etwa **121**. |
| Bleibt die Schätzung unverzerrt? | **Näherungsweise:** bei 50 Standorten je Arm Verzerrung unter 0,1 Prozentpunkten, bei 10 bis etwa 0,3 Punkte zur Null hin (Sicherheitsfaktor 1,8; 100 000 Experimente). |
| Fehlalarmrate ohne Wirkung? | Roh wie mit CUPED rund **4,9 %** (sehr verschieden, 50 Standorte je Arm, 100 000 Experimente). |
| Die Falle: Kovariate nach der Zuteilung? | Bei Faktor 1,4 (wahr **3,32 Punkte**) schätzt CUPED nur **1,96**: **41 %** der Wirkung gehen verloren, die Teststärke fällt von **74,4 %** (roh) auf **38,8 %**; mit Vorperiode steigt sie auf **84,3 %**. |
| Fällt die Falle im A/A-Test auf? | **Nein.** Fehlalarmrate **5,0 %**, wie ohne Fehler. |

## Befunde und Korrekturen gegenüber dem Plan

- **Ohne dauerhafte Unterschiede ist die Vorperiode wertlos.** Die Vorab-Messreihe auf dem Terminal-Gate fand
  ρ = 0 bei iid-Tagen; deshalb brauchte das Vehikel eine dauerhafte Standort-Eigenheit. Hier ist es die Abweichung der wahren
  Nachfrage-Streuung von der Planannahme.
- **Die Plan-Erwartung „CUPAC (gelerntes Modell) gewinnt“ ist hier nicht gebaut.** In der Vorab-Messreihe schlug ein
  Boosting-Modell die lineare Anpassung nicht; die Demo zeigt nur die lineare.
- **Gegenüber gemeinsamen Zufallszahlen** ([output-analysis-demo](https://github.com/sebastian-hanisch/output-analysis-demo))
  ist der Gewinn begrenzt: dort bis zum Faktor 63 (Auslastung 50 %, 5 % schneller), weil beide Systeme dieselben
  Zufallsströme sehen; hier höchstens 1/(1 − ρ²), weil die Kovariate nur beobachtet ist. Dafür braucht CUPED keine Kontrolle über die Zufallsströme.
- **Niveau und Abdeckung halten bei 50 Standorten je Arm:** roh wie mit CUPED rund 4,9 % Fehlalarm und rund 95 % Abdeckung
  (sehr verschieden, 100 000 Experimente). Ein Standardfehler, der die Schätzung von θ berücksichtigt, ist nicht gebaut.
- **Der Default-Seed 16** zeigt einen Fall, in dem CUPED das Ergebnis knapp über die Schwelle hebt (p = 0,053 roh, 0,046 mit
  CUPED); wie typisch das ist, zeigt die Wiederholung (bei verschiedenen Standorten Teststärke 42,1 % roh gegen 42,8 % mit CUPED: der
  Unterschied ist klein).

## Ehrliche Grenzen

| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die Standorte sind dauerhaft verschieden** | Sonst ist die Vorperiode wertlos und CUPED bringt nichts. | (dieses Stück) |
| **Die Kovariate steht vor der Zuteilung fest** | Eine Kovariate, auf die die Regel wirkt, nimmt Wirkung mit; das fällt im A/A-Test nicht auf. | (dieses Stück) |
| **Eine lineare Anpassung genügt** | Stärkere Zusammenhänge brauchen mehr als die Gerade. | (nicht Teil der Linie) |
| **Ein Test, eine Kennzahl** | Mehrere Kennzahlen mit je eigener Kovariate vervielfachen die Tests. | Viele Kennzahlen: Mehrfachtests und Gewinnerfluch |
| **Die Einheiten sind unabhängig** | Teilen sich Standorte Kundschaft oder Lager, braucht es andere Verfahren. | Interferenz und Switchback |
| **Es gibt eine Vorperiode** | Neue Standorte haben keine. | Differenz-von-Differenzen und synthetische Kontrolle |

Die Zahlen gelten für dieses erfundene Vehikel; die Standort-Eigenheit ist die Nachfrage-Streuung, in einem Betrieb sind es
Lage, Kundenstruktur oder Personal.

## Bezug zu OR

Laufen die Standorte eines Pilotbetriebs schon vorher dauerhaft verschieden und liegen die Daten vor, kann CUPED Standorte
sparen, solange man das Wissen über den Zustand davor vor der Zuteilung festhält.

## Verwandte Demos im Portfolio

- [ab-test-demo](https://github.com/sebastian-hanisch/ab-test-demo), [test-power-demo](https://github.com/sebastian-hanisch/test-power-demo):
  Vehikel und Teststärke; die Frage „wie viele Standorte“ steht dort.
- [output-analysis-demo](https://github.com/sebastian-hanisch/output-analysis-demo): gemeinsame Zufallszahlen als verwandte
  Varianzreduktion (siehe oben).
- [forecast-inventory-demo](https://github.com/sebastian-hanisch/forecast-inventory-demo): die Base-Stock-Regel des Vehikels.

## Verifikation

- **CUPED** (`tests/test_cuped.py`, `tests/test_oracle_cuped.py`): von Hand an einer Mini-Instanz (θ = 2,2, Differenz 3,0 → 0,8);
  gegen die Kleinste-Quadrate-Regression (mit θ innerhalb der Arme gleich dem Arm-Koeffizienten; der Schätzer der App mit
  gemeinsamem θ ist dieser Koeffizient mal S / (S + n/2·Δx²), S Quadratsumme innerhalb der Arme; beides auf 1e-10); Varianz-
  verhältnis gegen 1 − ρ² auf korrelierten Normaldaten; Welch auf den angepassten Werten gegen scipy; Fehlalarm und Abdeckung
  auf Normaldaten.
- **Vehikel:** Zweig-Test der Standort-Eigenheit (kleinere Dispersion, kleinerer Servicegrad); Mini-Instanz, Zufall und Test wie
  im ersten Stück.
- **Befunde:** die Zahlen der Befundtabelle stehen in `tests/test_claims.py`.
- **Presets, Oberfläche, Footer:** vollständig, Permalink eingerastet, AppTest-Rauchtest, Footer-Test.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App: ein Experiment mit Streudiagramm, tausend Wiederholungen, Vorperioden-Länge, Falle, Grenzen |
| `cup_constants.py` | Vehikel-Konstanten, Populationen, Regler-Grenzen, Presets |
| `cup_rng.py`, `cup_vehicle.py`, `cup_formulas.py`, `cup_stats.py` | Zufall, Standort-Fenster (mit Dispersion des Standorts), exakter Servicegrad, Welch-Test |
| `cup_evaluation.py` | Ziehung der Experimente, Roh- und CUPED-Schätzer, Zusammenfassungen |
| `cup_presets.py`, `cup_visualization.py` | Permalink, Presets; Plotly-Abbildungen (Achsen gesperrt) |
| `generate_precomputed.py`, `precomputed_sites.json` | vorgerechnete Standort-Populationen (3 × 2 000 Standorte) |
| `tools/measure_stueck6.py`, `tools/claims_numbers.py` | die Messreihe vor dem Text, README-Zahlen |
| `tests/` | Vehikel, Orakel, CUPED, Presets, Befunde, AppTest, Footer |

## Bewusst nicht umgesetzt

- **CUPAC** (gelerntes Modell statt Gerade, mit mehreren Vorab-Merkmalen): nicht gebaut.
- **Stratifizierung nach der Kovariate** und **Regressionsanpassung mit Interaktion** (Lin-Schätzer): nicht gebaut.
- **Standardfehler mit Schätzunsicherheit von θ:** nicht gebaut.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy (Verteilungsfunktionen).

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Experimente und Wirkungsmessung: A/B bis Logdaten](https://sebastianhanisch.net/konzepte-experimente-wirkungsmessung.html).
