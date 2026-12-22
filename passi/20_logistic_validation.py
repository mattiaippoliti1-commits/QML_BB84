"""Passo 20: regressione logistica contro soglia sul QBER, sul validation.

Un modello per tipo di rumore, addestrato sul misto delle f.
Stessa calibrazione (soglia randomizzata sugli H0 del validation) per entrambi.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.baselines import crea_logistica
from src.dataset import carica, carica_train_misto
from src.evaluate import calibra_soglia_randomizzata, tasso_allarmi
from src.features import FEATURE_MODELLI, NOMI_FEATURE

REPLICHE = range(5)
RUMORI = ("iid_fisso", "ge_fisso", "iid_variabile", "ge_variabile")
VALORI_F = (0.05, 0.10, 0.20)
FPR_TARGET = (0.01, 0.05)
N_TRAIN = 300   # per classe: lo stesso per logistica, SVM RBF e quantum kernel
COL_QBER = list(NOMI_FEATURE).index("qber")


def misura(punteggio, replica, rumore):
    """Tabella (f, metrica) con TPR a FPR 1%, TPR a FPR 5% e AUC."""
    righe = []
    for f in VALORI_F:
        X, y = carica(replica, rumore, f, "val")
        s = punteggio(X)
        riga = []
        for fpr in FPR_TARGET:
            soglia, gamma = calibra_soglia_randomizzata(s[y == 0], fpr)
            riga.append(tasso_allarmi(s[y == 1], soglia, gamma))
        riga.append(roc_auc_score(y, s))
        righe.append(riga)
    return np.array(righe)


for rumore in RUMORI:
    tab_qber, tab_log, coef = [], [], []
    for r in REPLICHE:
        X, y = carica_train_misto(r, rumore, VALORI_F, N_TRAIN)
        modello = crea_logistica().fit(X, y)
        coef.append(modello[-1].coef_[0])
        tab_qber.append(misura(lambda X: X[:, COL_QBER], r, rumore))
        tab_log.append(misura(modello.decision_function, r, rumore))

    q, l = np.array(tab_qber), np.array(tab_log)   # (replica, f, metrica)
    diff = l - q                                   # differenza appaiata per replica
    pesi = ", ".join(f"{n} {c:+.2f}" for n, c in zip(FEATURE_MODELLI, np.mean(coef, axis=0)))
    print(f"\n{rumore}   pesi: {pesi}")
    print("   f     metrica    QBER    logistica   differenza")
    for i, f in enumerate(VALORI_F):
        for j, nome in enumerate(("TPR@1%", "TPR@5%", "AUC")):
            print(f"  {f:.2f}   {nome:7s}   {q[:, i, j].mean():.3f}   {l[:, i, j].mean():.3f}"
                  f"      {diff[:, i, j].mean():+.3f} ± {diff[:, i, j].std(ddof=1):.3f}")