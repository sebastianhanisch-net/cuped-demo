"""Messreihe vor dem Text: CUPED auf Standort-Populationen mit persistenter Eigenheit (Stück 6)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import cup_constants as C  # noqa: E402
import cup_evaluation as E  # noqa: E402

sites = E.load_sites()
print("Standort-Eigenheit: sd des Standort-Mittels (8 Nachperioden-Fenster A) je Population; wahre Wirkung je z")
for pop in C.POPULATIONS:
    d = sites[pop]
    print(f"  {pop:18s}: sd Standortmittel {100*d['post_a'].mean(axis=1).std():.2f} Pkt.  sd Einzelfenster innerhalb Standort "
          f"{100*d['post_a'].std(axis=1, ddof=1).mean():.2f}  Wirkung " +
          "  ".join(f"z{z}: {100*E.true_effect(sites, pop, z):.2f}" for z in C.Z_GRID))
print("\nCUPED (Vorperiode L Fenster), z=1.2, n=50, R=3000: Varianzverhaeltnis, 1-rho^2, Teststaerke roh/CUPED, Verzerrung, Abdeckung")
for pop in C.POPULATIONS:
    for l in (1, 2, 4, 6):
        s = E.summarize(sites, pop, 1.2, 50, l, "vorab", reps=3000)
        print(f"  {pop:18s} L={l}: rho {s['rho']:+.3f} 1-rho^2 {1-s['rho_sq']:.3f} Varianzverh. {s['var_ratio']:.3f} | "
              f"Power roh {100*s['raw']['reject']:5.1f} % CUPED {100*s['cuped']['reject']:5.1f} % | Verz. roh {100*s['raw']['bias']:+.2f} "
              f"CUPED {100*s['cuped']['bias']:+.2f} | Abd. {100*s['raw']['coverage']:.1f}/{100*s['cuped']['coverage']:.1f} | "
              f"Breite {100*s['raw']['width']:.2f}/{100*s['cuped']['width']:.2f}")
print("\nA/A (z=1.0), sehr verschieden, L=4: Fehlalarm roh / CUPED")
s = E.summarize(sites, "sehr_verschieden", 1.0, 50, 4, "vorab", reps=4000)
print(f"  roh {100*s['raw']['reject']:.1f} %  CUPED {100*s['cuped']['reject']:.1f} %  Abdeckung {100*s['raw']['coverage']:.1f}/{100*s['cuped']['coverage']:.1f}")
print("\nDie Falle (Kovariate gleichzeitig unter der zugeteilten Regel), sehr verschieden, z=1.4, n=50, L=4:")
for mode in C.COV_MODES:
    s = E.summarize(sites, "sehr_verschieden", 1.4, 50, 4, mode, reps=3000)
    print(f"  {mode:13s}: wahr {100*s['truth']:.2f}  roh {100*s['raw']['mean']:+.2f}  CUPED {100*s['cuped']['mean']:+.2f}  Power roh {100*s['raw']['reject']:.1f}"
          f" CUPED {100*s['cuped']['reject']:.1f}  rho {s['rho']:+.3f}  Varianzverh. {s['var_ratio']:.3f}")
s = E.summarize(sites, "sehr_verschieden", 1.0, 50, 4, "gleichzeitig", reps=4000)
print(f"  A/A gleichzeitig: Fehlalarm roh {100*s['raw']['reject']:.1f} % CUPED {100*s['cuped']['reject']:.1f} %")
print("\nStandorte je Arm fuer 80 % (Normalformel mit gemessener Streuung), z=1.2, sehr verschieden, L=4:")
s = E.summarize(sites, "sehr_verschieden", 1.2, 50, 4, "vorab", reps=3000)
sd_raw, sd_c = s["raw"]["sd"], s["cuped"]["sd"]
print(f"  roh: sd Differenz {100*sd_raw:.2f} -> je Arm {int(np.ceil((2.8016**2)*(sd_raw**2*50)/(s['truth']**2)))} ; CUPED {int(np.ceil((2.8016**2)*(sd_c**2*50)/(s['truth']**2)))}")
