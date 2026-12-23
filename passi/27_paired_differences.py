"""Passo 27: differenze appaiate tra modelli sul validation.

Legge results/validation_models.csv (python3 -m scripts.validation_table).
Appaiate = stessa replica, quindi stesso train e stesse sessioni valutate.
"""
import csv

import numpy as np

RUMORI = ("iid_fisso", "ge_fisso", "iid_variabile", "ge_variabile")
CONFRONTI = (("quantum", "rbf"), ("quantum", "senza_ent"),
             ("quantum", "logistica"), ("quantum", "qber"))
# Confronti principali, fissati prima di vedere i risultati (fine Fase 4)
PRINCIPALI = {("ge_fisso", "0.05"), ("ge_variabile", "0.05")}

valori = {}
with open("results/validation_models.csv", newline="") as file:
    for riga in csv.DictReader(file):
        chiave = (riga["rumore"], riga["f"], riga["metodo"], riga["metrica"])
        valori.setdefault(chiave, {})[int(riga["replica"])] = float(riga["valore"])

for metrica in ("TPR@1%", "TPR@5%"):
    for a, b in CONFRONTI:
        print(f"\n{metrica}: {a} - {b}")
        for rumore in RUMORI:
            for f in ("0.05", "0.1"):
                va, vb = valori[rumore, f, a, metrica], valori[rumore, f, b, metrica]
                diff = np.array([va[r] - vb[r] for r in sorted(va)])
                segno = "  <- principale" if (rumore, f) in PRINCIPALI and metrica == "TPR@1%" else ""
                singole = " ".join(f"{d:+.3f}" for d in diff)
                print(f"   {rumore:14s} f={f:4s}  {diff.mean():+.3f} ± {diff.std(ddof=1):.3f}"
                      f"   [{singole}]{segno}")