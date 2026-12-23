"""Tabella di tutti i modelli sul validation set (tutte le repliche e gli scenari).

Scrive results/validation_models.csv, una riga per misura, e stampa
media ± deviazione standard tra le repliche.
"""
import csv
from pathlib import Path

import numpy as np

from src.baselines import addestra_baseline
from src.dataset import carica, carica_train_misto
from src.evaluate import metriche
from src.qml import cerca_svm_quantum

REPLICHE = range(5)
RUMORI = ("iid_fisso", "ge_fisso", "iid_variabile", "ge_variabile")
VALORI_F = (0.05, 0.10, 0.20)
METRICHE = ("TPR@1%", "TPR@5%", "AUC")
METODI = ("qber", "logistica", "rbf", "quantum", "senza_ent")
N_TRAIN = 300   # per classe
USCITA = Path("results/validation_models.csv")


def main():
    righe = []
    for rumore in RUMORI:
        for r in REPLICHE:
            X, y = carica_train_misto(r, rumore, VALORI_F, N_TRAIN)
            modelli = addestra_baseline(X, y)
            modelli["quantum"] = cerca_svm_quantum(X, y).decision_function
            modelli["senza_ent"] = cerca_svm_quantum(X, y, entanglement=False).decision_function
            for f in VALORI_F:
                X_val, y_val = carica(r, rumore, f, "val")
                for metodo in METODI:
                    s = modelli[metodo](X_val)
                    valori = metriche(s[y_val == 0], s[y_val == 1])
                    for metrica, valore in zip(METRICHE, valori):
                        righe.append((rumore, f, metodo, metrica, r, round(valore, 6)))

    USCITA.parent.mkdir(exist_ok=True)
    with open(USCITA, "w", newline="") as file:
        scrittore = csv.writer(file)
        scrittore.writerow(("rumore", "f", "metodo", "metrica", "replica", "valore"))
        scrittore.writerows(righe)

    for metrica in METRICHE:
        print(f"\n{metrica:14s}  f    " + "".join(f"{m:>17s}" for m in METODI))
        for rumore in RUMORI:
            for f in VALORI_F:
                celle = ""
                for metodo in METODI:
                    v = [x[5] for x in righe if x[:4] == (rumore, f, metodo, metrica)]
                    celle += f"    {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"
                print(f"{rumore:14s} {f:.2f}  {celle}")
    print(f"\nSalvato {USCITA} ({len(righe)} righe)")


if __name__ == "__main__":
    main()