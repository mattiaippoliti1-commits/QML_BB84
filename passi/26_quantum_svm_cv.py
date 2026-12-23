"""Passo 26: SVM con quantum kernel, C e s scelti in 5-fold CV sul train.

Validation e test non vengono usati: qui si guarda solo l'AUC in CV.
"""
from time import perf_counter

import numpy as np

from src.baselines import cerca_svm_rbf
from src.dataset import carica_train_misto
from src.qml import cerca_svm_quantum

REPLICHE = range(5)
RUMORI = ("iid_fisso", "ge_fisso", "iid_variabile", "ge_variabile")
VALORI_F = (0.05, 0.10, 0.20)
N_TRAIN = 300   # per classe

inizio = perf_counter()
for rumore in RUMORI:
    print(f"\n{rumore}")
    print("  replica   quantum (C, s)        AUC    senza ent. (C, s)     AUC"
          "    RBF (C, sqrt gamma)   AUC")
    auc = []
    for r in REPLICHE:
        X, y = carica_train_misto(r, rumore, VALORI_F, N_TRAIN)
        ricerche = (cerca_svm_quantum(X, y),
                    cerca_svm_quantum(X, y, entanglement=False),
                    cerca_svm_rbf(X, y))
        riga = f"     {r}   "
        for ricerca in ricerche:
            valori = list(ricerca.best_params_.values())   # [C, s] oppure [C, gamma]
            if ricerca is ricerche[-1]:
                valori[1] = np.sqrt(valori[1])
            riga += f"   ({valori[0]:>5}, {valori[1]:.3f})   {ricerca.best_score_:.3f}   "
        print(riga)
        auc.append([ricerca.best_score_ for ricerca in ricerche])
    medie = np.mean(auc, axis=0)
    print(f"  AUC media: quantum {medie[0]:.3f}, senza ent. {medie[1]:.3f}, RBF {medie[2]:.3f}")

print(f"\nTempo totale: {perf_counter() - inizio:.0f} s")