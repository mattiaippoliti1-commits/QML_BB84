"""Passo 21: SVM con kernel RBF contro logistica e soglia QBER, sul validation.

Stesso train misto, stesse feature, stessa calibrazione per tutti.
"""
import numpy as np

from src.baselines import cerca_svm_rbf, crea_logistica
from src.dataset import carica, carica_train_misto
from src.evaluate import metriche
from src.features import NOMI_FEATURE

REPLICHE = range(5)
RUMORI = ("iid_fisso", "ge_fisso", "iid_variabile", "ge_variabile")
VALORI_F = (0.05, 0.10, 0.20)
N_TRAIN = 300   # per classe
COL_QBER = list(NOMI_FEATURE).index("qber")

for rumore in RUMORI:
    risultati = {"qber": [], "logistica": [], "rbf": []}
    print(f"\n{rumore}")

    for r in REPLICHE:
        X, y = carica_train_misto(r, rumore, VALORI_F, N_TRAIN)
        logistica = crea_logistica().fit(X, y)
        rbf = cerca_svm_rbf(X, y)
        scelta = rbf.best_params_
        print(f"  replica {r}: C = {scelta['svc__C']}, gamma = {scelta['svc__gamma']}, "
              f"AUC in CV {rbf.best_score_:.3f}")

        punteggi = {
            "qber": lambda X: X[:, COL_QBER],
            "logistica": logistica.decision_function,
            "rbf": rbf.decision_function,
        }
        for nome, punteggio in punteggi.items():
            righe = []
            for f in VALORI_F:
                X_val, y_val = carica(r, rumore, f, "val")
                s = punteggio(X_val)
                righe.append(metriche(s[y_val == 0], s[y_val == 1]))
            risultati[nome].append(righe)

    tab = {nome: np.array(v) for nome, v in risultati.items()}   # (replica, f, metrica)
    diff = tab["rbf"] - tab["logistica"]
    print("   f     metrica   QBER    logist.  RBF     RBF - logistica")
    for i, f in enumerate(VALORI_F):
        for j, nome in enumerate(("TPR@1%", "TPR@5%", "AUC")):
            medie = "   ".join(f"{tab[m][:, i, j].mean():.3f}" for m in tab)
            print(f"  {f:.2f}   {nome:7s}  {medie}   "
                  f"{diff[:, i, j].mean():+.3f} ± {diff[:, i, j].std(ddof=1):.3f}")