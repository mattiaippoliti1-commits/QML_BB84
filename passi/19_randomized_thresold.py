"""Passo 19: soglia semplice e soglia randomizzata nel canale i.i.d. fisso.

Confronta il TPR misurato sul validation con quello esatto della binomiale.
"""
import numpy as np
from scipy.stats import binom

from src.dataset import carica
from src.evaluate import calibra_soglia, calibra_soglia_randomizzata, tasso_allarmi
from src.features import NOMI_FEATURE

REPLICHE = range(5)
N_PUB = 1000
Q = 0.03
F = 0.05
COL_QBER = list(NOMI_FEATURE).index("qber")


def tpr_teorico(fpr_target):
    """TPR esatto della soglia randomizzata: il massimo possibile a questo FPR."""
    q_eve = Q + F * (1 - 2 * Q) / 4
    k = int(binom.ppf(1 - fpr_target, N_PUB, Q))
    gamma = (fpr_target - binom.sf(k, N_PUB, Q)) / binom.pmf(k, N_PUB, Q)
    return binom.sf(k, N_PUB, q_eve) + gamma * binom.pmf(k, N_PUB, q_eve)


for fpr_target in (0.01, 0.05):
    semplice, randomizzata = [], []
    for r in REPLICHE:
        X, y = carica(r, "iid_fisso", F, "val")
        h0, h1 = X[y == 0, COL_QBER], X[y == 1, COL_QBER]

        soglia = calibra_soglia(h0, fpr_target)
        semplice.append((tasso_allarmi(h0, soglia), tasso_allarmi(h1, soglia)))

        soglia, gamma = calibra_soglia_randomizzata(h0, fpr_target)
        randomizzata.append((tasso_allarmi(h0, soglia, gamma),
                             tasso_allarmi(h1, soglia, gamma)))

    print(f"\nFPR richiesto {fpr_target:.0%}, f = {F}")
    for nome, coppie in (("semplice", semplice), ("randomizzata", randomizzata)):
        fpr, tpr = np.mean(coppie, axis=0)
        dev = np.std([t for _, t in coppie], ddof=1)
        print(f"  {nome:13s} FPR {fpr:.4f}   TPR {tpr:.3f} ± {dev:.3f}")
    print(f"  teoria        FPR {fpr_target:.4f}   TPR {tpr_teorico(fpr_target):.3f}")